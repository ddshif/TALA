"""Bias-aware Stage attention for the model-global compact Base dictionary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _append_active_base_rows(D, BANK, IDS, SLOT, INSERT, ROW_WIDTH: tl.constexpr, TILE: tl.constexpr, ID_STRIDE: tl.constexpr):
    request = tl.program_id(0)
    if tl.load(INSERT + request):
        idx = tl.load(IDS + request*ID_STRIDE)
        slot = tl.load(SLOT + request)
        columns = tl.arange(0, TILE)
        row = tl.load(D + idx * ROW_WIDTH + columns, columns < ROW_WIDTH, other=0)
        tl.store(BANK + slot * ROW_WIDTH + columns, row, columns < ROW_WIDTH)


def append_active_base_rows(dictionary, bank, ids, slots, insert):
    """Only the first request carrying a novel ID writes its group slot."""
    width = dictionary.shape[1]
    _append_active_base_rows[(ids.numel(),)](dictionary, bank, ids, slots, insert, width,
                                            triton.next_power_of_2(width), ids.stride(0), num_warps=4)


@triton.jit
def _contract_left(lhs, rhs, acc, COMPENSATED: tl.constexpr):
    high = lhs.to(tl.bfloat16)
    acc = tl.dot(high, rhs, acc)
    if COMPENSATED:
        low = (lhs - high.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(low, rhs, acc)
    return acc


@triton.jit(do_not_specialize=["LENGTH"])
def _stage_split(
    Q, QP, STAGE, POSITION, BETA, SLOTS, LOGITS, PARTIAL, MAXIMUM, MASS, DEVICE_LENGTH,
    LENGTH, HEADS: tl.constexpr, RANK: tl.constexpr, POS: tl.constexpr,
    ACTIVE: tl.constexpr, STAGE_STRIDE: tl.constexpr, POS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, SPLITS: tl.constexpr, GROUP_H: tl.constexpr,
    TILE_T: tl.constexpr, TILE_R: tl.constexpr, TILE_P: tl.constexpr,
    SPLIT_SPAN: tl.constexpr, SCALE: tl.constexpr, DYNAMIC: tl.constexpr,
    COMPENSATED: tl.constexpr, TAIL_R: tl.constexpr = 0,
):
    batch, head_group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    heads = head_group * GROUP_H + tl.arange(0, GROUP_H)
    head_flat = batch * HEADS + heads
    rank = tl.arange(0, TILE_R)
    posdim = tl.arange(0, TILE_P)
    query = tl.load(Q + head_flat[:, None] * RANK + rank[None, :],
                    (heads[:, None] < HEADS) & (rank[None, :] < RANK), 0)
    query_pos = tl.load(QP + head_flat[:, None] * POS + posdim[None, :],
                        (heads[:, None] < HEADS) & (posdim[None, :] < POS), 0)
    if TAIL_R:
        tail_rank = TILE_R + tl.arange(0, TAIL_R)
        query_tail = tl.load(Q + head_flat[:, None] * RANK + tail_rank[None, :],
                             (heads[:, None] < HEADS) & (tail_rank[None, :] < RANK), 0)
        partial_tail = tl.full((GROUP_H, TAIL_R), 0., tl.float32)
    m = tl.full((GROUP_H,), -float("inf"), tl.float32)
    mass = tl.full((GROUP_H,), 0., tl.float32)
    partial = tl.full((GROUP_H, TILE_R), 0., tl.float32)
    active_length = tl.load(DEVICE_LENGTH) + 1 if DYNAMIC else LENGTH
    span = tl.maximum(0, tl.minimum(SPLIT_SPAN, active_length - split * SPLIT_SPAN))
    for tile in range(tl.cdiv(span, TILE_T)):
        token = split * SPLIT_SPAN + tile * TILE_T + tl.arange(0, TILE_T)
        legal = token < active_length
        stage = tl.load(STAGE + batch * STAGE_STRIDE + token[:, None] * RANK + rank[None, :],
                        legal[:, None] & (rank[None, :] < RANK), 0)
        pos = tl.load(POSITION + batch * POS_STRIDE + token[:, None] * POS + posdim[None, :],
                      legal[:, None] & (posdim[None, :] < POS), 0)
        ty = tl.load(SLOTS + batch * SLOT_STRIDE + token, legal, 0)
        base = tl.load(BETA + head_flat[:, None] * ACTIVE + ty[None, :],
                       legal[None, :] & (heads[:, None] < HEADS), 0)
        score = _contract_left(query, tl.trans(stage), tl.dot(query_pos, tl.trans(pos)),
                               COMPENSATED)
        if TAIL_R:
            stage_tail = tl.load(STAGE + batch * STAGE_STRIDE + token[:, None] * RANK + tail_rank[None, :],
                                 legal[:, None] & (tail_rank[None, :] < RANK), 0)
            score = _contract_left(query_tail, tl.trans(stage_tail), score, COMPENSATED)
        score = tl.where(legal[None, :], (score + base) * SCALE, -float("inf"))
        tl.store(LOGITS + head_flat[:, None] * LENGTH + token[None, :], score,
                 (heads[:, None] < HEADS) & legal[None, :])
        next_m = tl.maximum(m, tl.max(score, axis=1))
        weights = tl.exp(score - next_m[:, None])
        previous = tl.exp(m - next_m)
        partial = _contract_left(weights, stage, partial * previous[:, None], COMPENSATED)
        if TAIL_R:
            partial_tail = _contract_left(weights, stage_tail, partial_tail * previous[:, None], COMPENSATED)
        mass = mass * previous + tl.sum(weights, axis=1)
        m = next_m
    state = head_flat * SPLITS + split
    tl.store(MAXIMUM + state, m, heads < HEADS)
    tl.store(MASS + state, mass, heads < HEADS)
    tl.store(PARTIAL + state[:, None] * RANK + rank[None, :], partial,
             (heads[:, None] < HEADS) & (rank[None, :] < RANK))
    if TAIL_R:
        tl.store(PARTIAL + state[:, None] * RANK + tail_rank[None, :], partial_tail,
                 (heads[:, None] < HEADS) & (tail_rank[None, :] < RANK))


@triton.jit
def _merge_stage(MAXIMUM, MASS, PARTIAL, RESULT, LSE,
                 RANK: tl.constexpr, SPLITS: tl.constexpr, BLOCK_S: tl.constexpr,
                 BLOCK_R: tl.constexpr):
    head = tl.program_id(0)
    offset_r = tl.program_id(1) * BLOCK_R
    rank = offset_r + tl.arange(0, BLOCK_R)
    splits = tl.arange(0, BLOCK_S)
    row = head * SPLITS + splits
    maxima = tl.load(MAXIMUM + row, splits < SPLITS, -float("inf"))
    mass = tl.load(MASS + row, splits < SPLITS, 0.)
    m = tl.max(maxima, axis=0)
    factor = tl.exp(maxima - m)
    denom = tl.sum(mass * factor, axis=0)
    partial = tl.load(PARTIAL + row[:, None] * RANK + rank[None, :],
                      (splits[:, None] < SPLITS) & (rank[None, :] < RANK), 0.)
    out = tl.sum(partial * factor[:, None], axis=0) / denom
    tl.store(RESULT + head * RANK + rank, out, rank < RANK)
    if offset_r == 0:
        tl.store(LSE + head, m + tl.log(denom))


@triton.jit(do_not_specialize=["LENGTH"])
def _accumulate_type_mass(LOGITS, LSE, SLOTS, ALPHA, DEVICE_LENGTH, LENGTH,
                          HEADS: tl.constexpr, ACTIVE: tl.constexpr,
                          SLOT_STRIDE: tl.constexpr, BLOCK: tl.constexpr, DYNAMIC: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    b = bh // HEADS
    active_length = tl.load(DEVICE_LENGTH) + 1 if DYNAMIC else LENGTH
    legal = t < active_length
    logit = tl.load(LOGITS + bh * LENGTH + t, legal, -float("inf"))
    lse = tl.load(LSE + bh)
    typ = tl.load(SLOTS + b * SLOT_STRIDE + t, legal, 0)
    tl.atomic_add(ALPHA + bh * ACTIVE + typ, tl.exp(logit - lse), legal, sem="relaxed")


@triton.jit(do_not_specialize=["LENGTH"])
def _gather_type_mass(LOGITS, LSE, PREFIX_POS, PREFIX_OFF, TAIL_HEAD, TAIL_NEXT, ALPHA, LENGTH,
                      HEADS: tl.constexpr, ACTIVE: tl.constexpr, PREFIX_LENGTH: tl.constexpr,
                      TAIL_CAPACITY: tl.constexpr, TYPES: tl.constexpr, POSITIONS: tl.constexpr,
                      CONTIGUOUS_PREFIX: tl.constexpr = False):
    row = tl.program_id(0)
    batch = row // HEADS
    types = tl.program_id(1) * TYPES + tl.arange(0, TYPES)
    access = types < ACTIVE
    begin = tl.load(PREFIX_OFF + batch * (ACTIVE + 1) + types, access, 0)
    end = tl.load(PREFIX_OFF + batch * (ACTIVE + 1) + types + 1, access, 0)
    norm = tl.load(LSE + row)
    offsets = tl.arange(0, POSITIONS)
    sums = tl.full((TYPES, POSITIONS), 0., tl.float32)
    turns = tl.cdiv(tl.max(end - begin, axis=0), POSITIONS)
    for chunk in range(turns):
        slot = begin[:, None] + chunk * POSITIONS + offsets[None, :]
        legal = slot < end[:, None]
        source = slot if CONTIGUOUS_PREFIX else tl.load(
            PREFIX_POS + batch * PREFIX_LENGTH + slot, legal, 0,
        )
        logits = tl.load(LOGITS + row * LENGTH + source, legal, -float("inf"))
        sums += tl.exp(logits - norm)
    mass = tl.sum(sums, axis=1)
    newest = tl.load(TAIL_HEAD + batch * ACTIVE + types, access, -1)
    while tl.max(newest, axis=0) >= 0:
        legal_tail = newest >= 0
        logits = tl.load(LOGITS + row * LENGTH + newest, legal_tail, -float("inf"))
        mass += tl.exp(logits - norm)
        newest = tl.load(TAIL_NEXT + batch * TAIL_CAPACITY + newest - PREFIX_LENGTH, legal_tail, -1)
    tl.store(ALPHA + row * ACTIVE + types, mass, access)


@triton.jit
def _bucketed_type_tile(LOGITS, PREFIX_OFF, TAIL_HEAD, TAIL_NEXT, batch, types, access,
                        norm, ACTIVE: tl.constexpr, PREFIX_LENGTH: tl.constexpr,
                        TAIL_CAPACITY: tl.constexpr, TYPES: tl.constexpr, POSITIONS: tl.constexpr):
    begin = tl.load(PREFIX_OFF + batch * (ACTIVE + 1) + types, access, 0)
    end = tl.load(PREFIX_OFF + batch * (ACTIVE + 1) + types + 1, access, 0)
    offsets = tl.arange(0, POSITIONS)
    sums = tl.full((TYPES, POSITIONS), 0., tl.float32)
    for chunk in range(tl.cdiv(tl.max(end - begin, axis=0), POSITIONS)):
        source = begin[:, None] + chunk * POSITIONS + offsets[None, :]
        value = tl.load(LOGITS + source, source < end[:, None], -float("inf"))
        sums += tl.exp(value - norm)
    mass = tl.sum(sums, axis=1)
    newest = tl.load(TAIL_HEAD + batch * ACTIVE + types, access, -1)
    while tl.max(newest, axis=0) >= 0:
        legal = newest >= 0
        values = tl.load(LOGITS + newest, legal, -float("inf"))
        mass += tl.exp(values - norm)
        newest = tl.load(TAIL_NEXT + batch * TAIL_CAPACITY + newest - PREFIX_LENGTH, legal, -1)
    return mass


@triton.jit(do_not_specialize=["LENGTH"])
def _gather_bucketed_type_mass(LOGITS, LSE, ORDER, PREFIX_OFF, TAIL_HEAD, TAIL_NEXT, ALPHA, LENGTH,
                              HEADS: tl.constexpr, ACTIVE: tl.constexpr, PREFIX_LENGTH: tl.constexpr,
                              TAIL_CAPACITY: tl.constexpr, HOT_TYPES: tl.constexpr,
                              COLD_TYPES: tl.constexpr, COLD_POSITIONS: tl.constexpr):
    row = tl.program_id(0)
    batch = row // HEADS
    block = tl.program_id(1)
    norm = tl.load(LSE + row)
    if block < HOT_TYPES:
        # Give the largest prefix segments a CTA each before grouping shorter segments.
        hot_ordinal = block + tl.arange(0, 1)
        hot_access = hot_ordinal < ACTIVE
        hot_types = tl.load(ORDER + batch * ACTIVE + hot_ordinal, hot_access, 0)
        hot_mass = _bucketed_type_tile(LOGITS + row * LENGTH, PREFIX_OFF, TAIL_HEAD, TAIL_NEXT,
                                  batch, hot_types, hot_access, norm,
                                  ACTIVE, PREFIX_LENGTH, TAIL_CAPACITY, 1, 128)
        tl.store(ALPHA + row * ACTIVE + hot_types, hot_mass, hot_access)
    else:
        cold_ordinal = HOT_TYPES + (block - HOT_TYPES) * COLD_TYPES + tl.arange(0, COLD_TYPES)
        cold_access = cold_ordinal < ACTIVE
        cold_types = tl.load(ORDER + batch * ACTIVE + cold_ordinal, cold_access, 0)
        cold_mass = _bucketed_type_tile(LOGITS + row * LENGTH, PREFIX_OFF, TAIL_HEAD, TAIL_NEXT,
                                  batch, cold_types, cold_access, norm,
                                  ACTIVE, PREFIX_LENGTH, TAIL_CAPACITY, COLD_TYPES, COLD_POSITIONS)
        tl.store(ALPHA + row * ACTIVE + cold_types, cold_mass, cold_access)


def bucketed_type_mass(logits, lse, order, prefix_off, tail_head, tail_next, prefix_length, out):
    batch, heads, length = logits.shape
    active = order.shape[-1]
    hot_types = min(active, 16)
    cold_types, cold_positions = 64, 4
    blocks = hot_types + triton.cdiv(active - hot_types, cold_types)
    _gather_bucketed_type_mass[(batch * heads, blocks)](
        logits, lse, order, prefix_off, tail_head, tail_next, out, length, heads, active,
        prefix_length, tail_next.shape[-1], hot_types, cold_types, cold_positions, num_warps=4,
    )


def fused_stage_and_mass(query_stage, query_pos, stage, pos, base_scores, slots, *, scale,
                         device_position=None, tile_tokens=32, compensated=True, mass_index=None,
                         split_features=False, reuse_beta=False):
    """Stage uses one history scan and a joint softmax with exact Base bias."""
    batch, heads, rank = query_stage.shape
    length = stage.shape[1]
    active = base_scores.shape[-1]
    pos_width = pos.shape[-1]
    if any(x.dtype != torch.bfloat16 for x in (stage, pos, query_pos)):
        raise ValueError("the fused compact reader requires BF16 Stage and Pos")
    if (any(x.stride(-1) != 1 for x in (stage, pos, slots)) or
            stage.stride(-2) != rank or pos.stride(-2) != pos_width):
        raise ValueError("the fused compact reader requires row-contiguous Stage, Pos and indices")
    if tile_tokens not in (32, 64):
        raise ValueError("the fused compact reader supports 32 or 64 positions per tile")
    # Keep a moderate number of CTAs while limiting width-dependent partials
    # for high B*T. All current supported spans are multiples of BLOCK_T.
    span = 256 if batch == 1 else 512
    splits = triton.cdiv(length, span)
    logits = base_scores.new_empty((batch, heads, length))
    partial = base_scores.new_empty((batch, heads, splits, rank))
    maxima = base_scores.new_empty((batch, heads, splits))
    masses = torch.empty_like(maxima)
    length_pointer = base_scores if device_position is None else device_position
    dynamic = device_position is not None
    if split_features and rank != 176:
        raise ValueError("split feature geometry is implemented for a 176-wide Stage")
    rank_tile = 128 if split_features else triton.next_power_of_2(rank)
    rank_tail = 64 if split_features else 0
    _stage_split[(batch, triton.cdiv(heads, 16), splits)](
        query_stage.contiguous(), query_pos.contiguous(), stage, pos, base_scores, slots,
        logits, partial, maxima, masses, length_pointer, length, heads, rank, pos_width, active,
        stage.stride(0), pos.stride(0), slots.stride(0), splits, 16, tile_tokens,
        rank_tile, triton.next_power_of_2(pos_width), span, scale, dynamic,
        compensated, rank_tail,
        num_warps=4, num_stages=1,
    )
    reduced = base_scores.new_empty((batch, heads, rank))
    lse = base_scores.new_empty((batch, heads))
    _merge_stage[(batch * heads, triton.cdiv(rank, 32))](
        maxima, masses, partial, reduced, lse,
        rank, splits, triton.next_power_of_2(splits), 32, num_warps=4,
    )
    # The preceding Stage kernel is the last score consumer. CUDA stream
    # ordering makes the same contiguous buffer available for type masses.
    if mass_index is None:
        alpha = base_scores.zero_() if reuse_beta else torch.zeros_like(base_scores)
        _accumulate_type_mass[(triton.cdiv(length, 256), batch * heads)](
            logits, lse, slots, alpha, length_pointer, length, heads, active, slots.stride(0), 256,
            dynamic, num_warps=4,
        )
    else:
        alpha = base_scores if reuse_beta else torch.empty_like(base_scores)
        prefix_pos, prefix_off, tail_head, tail_next = mass_index
        if prefix_off.shape != (batch, active + 1) or tail_head.shape != (batch, active):
            raise ValueError("type-mass metadata does not match the packed active tables")
        if isinstance(prefix_pos, tuple):
            prefix_length, order = prefix_pos
            bucketed_type_mass(logits, lse, order, prefix_off, tail_head, tail_next, prefix_length, alpha)
        else:
            token_major = isinstance(prefix_pos, int)
            prefix_length = prefix_pos if token_major else prefix_pos.shape[-1]
            _gather_type_mass[(batch * heads, triton.cdiv(active, 8))](
                logits, lse, alpha if token_major else prefix_pos,
                prefix_off, tail_head, tail_next, alpha, length,
                heads, active, prefix_length, tail_next.shape[-1], 8, 16, token_major,
                num_warps=4,
            )
    return reduced, alpha
