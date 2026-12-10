"""Prepare FP32 logits and store Torch softmax output as separate BF16 limbs."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _scale_prefix(
    SCORES, BASE, STAGE, CURSOR, count, length: tl.constexpr, scale: tl.constexpr,
    block: tl.constexpr, has_cursor: tl.constexpr, sum_scores: tl.constexpr,
    packed_span: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    in_bounds = offsets < count
    score = tl.load(SCORES + offsets, in_bounds, 0)
    if sum_scores:
        score = _add_content_scores(score, BASE, STAGE, offsets, in_bounds, packed_span)
    score = score * scale
    if has_cursor:
        last = tl.load(CURSOR)
        keep = offsets % length <= last
        score = tl.where(last < 0, 0., tl.where(keep, score, -float("inf")))
    tl.store(SCORES + offsets, score, in_bounds)


@triton.jit
def _add_content_scores(score, BASE, STAGE, offsets, legal, packed_span: tl.constexpr):
    if packed_span:
        high = offsets + (offsets // packed_span) * packed_span
        low = high + packed_span
        score = score + tl.load(BASE + high, legal, 0)
        score = score + tl.load(BASE + low, legal, 0)
        score = score + tl.load(STAGE + high, legal, 0)
        score = score + tl.load(STAGE + low, legal, 0)
    else:
        score = score + tl.load(BASE + offsets, legal, 0)
        score = score + tl.load(STAGE + offsets, legal, 0)
    return score


@triton.jit(
    do_not_specialize=["length", "use_cursor"],
    do_not_specialize_on_alignment=["length", "use_cursor"],
)
def _stable_tiled_softmax_parts(
    SCORES, CURSOR, PARTS, length, use_cursor,
    heads: tl.constexpr, scale: tl.constexpr, block: tl.constexpr,
    return_fp32: tl.constexpr,
):
    row = tl.program_id(0)
    tokens = tl.arange(0, block)
    valid = length
    if use_cursor:
        valid = tl.minimum(valid, tl.load(CURSOR).to(tl.int32) + 1)
    keep = tokens < valid
    offsets = row * length + tokens
    raw_score = tl.load(SCORES + offsets, keep, 0.0)
    score = tl.where(keep, raw_score * scale, -float("inf"))
    maximum = tl.max(score, 0)
    safe_maximum = tl.where(maximum == -float("inf"), 0., maximum)
    weight = tl.exp(score - safe_maximum)
    total = tl.sum(weight, 0)
    probability = tl.div_rn(weight, tl.where(total > 0, total, 1.))
    if return_fp32:
        tl.store(PARTS + offsets, probability, tokens < length)
    else:
        high = probability.to(tl.bfloat16)
        low = (probability - high.to(tl.float32)).to(tl.bfloat16)
        span = heads * length
        packed = offsets + (row // heads) * span
        tl.store(PARTS + packed, high, tokens < length)
        tl.store(PARTS + packed + span, low, tokens < length)


@triton.jit
def _scale_mask(
    SCORES, BASE, STAGE, KEEP, length: tl.constexpr, heads: tl.constexpr,
    mask_batch: tl.constexpr, mask_head: tl.constexpr, mask_token: tl.constexpr,
    scale: tl.constexpr, block: tl.constexpr, sum_scores: tl.constexpr, packed_span: tl.constexpr,
):
    row = tl.program_id(0)
    tokens = tl.arange(0, block)
    in_bounds = tokens < length
    mask_row = (row // heads) * mask_batch + (row % heads) * mask_head
    keep = tl.load(KEEP + mask_row + tokens * mask_token, in_bounds, False)
    any_legal = tl.sum(keep.to(tl.int32), axis=0) != 0
    offsets = row * length + tokens
    score = tl.load(SCORES + offsets, in_bounds, 0)
    if sum_scores:
        score = _add_content_scores(score, BASE, STAGE, offsets, in_bounds, packed_span)
    score = score * scale
    ready = tl.where(any_legal, tl.where(keep, score, -float("inf")), 0.)
    tl.store(SCORES + offsets, ready, in_bounds)


@triton.jit(do_not_specialize=["count"])
def _store_probability_parts(
    PROBS, HIGH, LOW, MASK, count, length: tl.constexpr, heads: tl.constexpr,
    prefix_mask: tl.constexpr, explicit_mask: tl.constexpr,
    mask_batch: tl.constexpr, mask_head: tl.constexpr, mask_token: tl.constexpr,
    src_batch: tl.constexpr, src_head: tl.constexpr, src_token: tl.constexpr,
    packed: tl.constexpr, block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    row = offsets // length
    source = (row // heads) * src_batch + (row % heads) * src_head + offsets % length * src_token
    probability = tl.load(PROBS + source, valid, 0)
    if prefix_mask:
        probability = tl.where(offsets % length <= tl.load(MASK), probability, 0.)
    if explicit_mask:
        row = offsets // length
        mask_offsets = ((row // heads) * mask_batch + (row % heads) * mask_head +
                        (offsets % length) * mask_token)
        keep = tl.load(MASK + mask_offsets, valid, False)
        probability = tl.where(keep, probability, 0.)
    high = probability.to(tl.bfloat16)
    low = (probability - high.to(tl.float32)).to(tl.bfloat16)
    if packed:
        batch_span = heads * length
        high_offsets = offsets + (offsets // batch_span) * batch_span
        low_offsets = high_offsets + batch_span
    else:
        high_offsets = offsets
        low_offsets = offsets
    tl.store(HIGH + high_offsets, high, valid)
    tl.store(LOW + low_offsets, low, valid)


@triton.jit(do_not_specialize=["count"])
def _combine_value_parts(HIGH_AV, LOW_AV, HIGH, LOW, count, batch_span: tl.constexpr,
                         project_batch: tl.constexpr, project_width: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    if batch_span:
        high_offsets = offsets + (offsets // batch_span) * batch_span
        low_offsets = high_offsets + batch_span
    else:
        high_offsets = offsets
        low_offsets = offsets
    weighted = tl.load(HIGH_AV + high_offsets, valid, 0) + tl.load(LOW_AV + low_offsets, valid, 0)
    high = weighted.to(tl.bfloat16)
    low = (weighted - high.to(tl.float32)).to(tl.bfloat16)
    if project_batch:
        request = offsets // batch_span
        head = (offsets % batch_span) // project_width
        high_dst = (head * (2 * project_batch) + request) * project_width + offsets % project_width
        low_dst = high_dst + project_batch * project_width
    else:
        high_dst = offsets
        low_dst = offsets
    tl.store(HIGH + high_dst, high, valid)
    tl.store(LOW + low_dst, low, valid)


@triton.jit(do_not_specialize=["count"])
def _combine_projected_values(BASE_HIGH, BASE_LOW, STAGE_HIGH, STAGE_LOW, VALUE, count,
                              projection_span: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    if projection_span:
        high_offsets = offsets + (offsets // projection_span) * projection_span
        low_offsets = high_offsets + projection_span
    else:
        high_offsets = offsets
        low_offsets = offsets
    base = tl.load(BASE_HIGH + high_offsets, valid, 0) + tl.load(BASE_LOW + low_offsets, valid, 0)
    stage = tl.load(STAGE_HIGH + high_offsets, valid, 0) + tl.load(STAGE_LOW + low_offsets, valid, 0)
    # Match Python sum([base, stage]) and the final BF16 boundary.
    result = ((0. + base) + stage).to(tl.bfloat16)
    tl.store(VALUE + offsets, result, valid)


def _mask_arguments(values, legal, device_position):
    if values.ndim != 3 or not values.is_cuda or not values.is_contiguous() or values.dtype != torch.float32:
        raise ValueError("expected contiguous CUDA FP32 [batch, heads, history] input")
    if not values.numel():
        raise ValueError("expected a nonempty attention row")
    if device_position is not None:
        if (legal is not None or device_position.device != values.device or device_position.numel() != 1 or
                device_position.dtype not in {torch.int32, torch.int64}):
            raise ValueError("expected an exclusive scalar CUDA position on the scores device")
        return device_position, (0, 0, 0)
    if legal is None:
        return values, (0, 0, 0)
    batch, heads, length = values.shape
    if (legal.ndim != 4 or legal.dtype != torch.bool or legal.device != values.device or
            legal.shape[0] not in {1, batch} or legal.shape[1] not in {1, heads} or
            legal.shape[2:] != (1, length)):
        raise ValueError("expected broadcastable boolean [batch, heads, 1, history] mask")
    return legal, (legal.stride(0) if legal.shape[0] > 1 else 0,
                   legal.stride(1) if legal.shape[1] > 1 else 0, legal.stride(-1))


def prepare_decode_scores_(scores, scale, *, legal=None, device_position=None, score_terms=None,
                           packed_query_scores=False):
    """Scale in FP32 and match the native safe logits for empty attention rows."""
    mask, strides = _mask_arguments(scores, legal, device_position)
    batch, heads, length = scores.shape
    sum_scores = score_terms is not None
    base, stage = score_terms if sum_scores else (scores, scores)
    term_shape = (batch, 2 * heads, length) if packed_query_scores else scores.shape
    if packed_query_scores and not sum_scores:
        raise ValueError("packed content scores require two score tensors")
    if sum_scores and any(term.shape != term_shape or term.dtype != scores.dtype or
                          term.device != scores.device or not term.is_contiguous() for term in (base, stage)):
        raise ValueError("score contributions require matching contiguous FP32 storage")
    packed_span = heads * length if packed_query_scores else 0
    if device_position is not None or (legal is None and sum_scores):
        block = 256
        _scale_prefix[(triton.cdiv(scores.numel(), block),)](
            scores, base, stage, mask, scores.numel(), length, scale, block,
            device_position is not None, sum_scores, packed_span, num_warps=4, enable_fp_fusion=False,
        )
    elif legal is not None:
        if length > 32768:
            raise ValueError("explicit score preparation supports history up to 32768")
        _scale_mask[(batch * heads,)](
            scores, base, stage, mask, length, heads, *strides, scale, triton.next_power_of_2(length),
            sum_scores, packed_span, num_warps=8 if length > 8192 else 4, enable_fp_fusion=False,
        )
    else:
        scores.mul_(scale)


def canonical_tiled_softmax_parts(scores, scale, device_position=None):
    """Pack the FP32 prefix probability into its original two BF16 limbs."""
    _mask_arguments(scores, None, device_position)
    batch, heads, length = scores.shape
    if length > 4096 or scores.numel() < 2:
        raise ValueError("canonical tiled softmax requires 1–4096 positions and at least two scores")
    cursor = device_position
    if cursor is None:
        cursor = scores.view(-1)[:2].view(torch.int64)
    parts = torch.empty((batch, 2 * heads, length), dtype=torch.bfloat16, device=scores.device)
    _stable_tiled_softmax_parts[(batch * heads,)](
        scores, cursor, parts, length, int(device_position is not None),
        heads, scale, triton.next_power_of_2(length), False,
        num_warps=4, enable_fp_fusion=False,
    )
    return parts


def probability_parts(probs, *, legal=None, device_position=None, packed=False):
    """Emit separate rows per limb, optionally in one contiguous BMM input."""
    mask, strides = _mask_arguments(probs, legal, device_position)
    batch, heads, length = probs.shape
    if packed:
        high = torch.empty((batch, 2 * heads, length), device=probs.device, dtype=torch.bfloat16)
        low = high
    else:
        high = torch.empty_like(probs, dtype=torch.bfloat16)
        low = torch.empty_like(high)
    block = 256
    _store_probability_parts[(triton.cdiv(probs.numel(), block),)](
        probs, high, low, mask, probs.numel(), length, heads, device_position is not None,
        legal is not None, *strides, *probs.stride(), packed, block, num_warps=4,
    )
    return high, None if packed else low


def pack_query_limbs(query):
    """Read noncontiguous projected Q and write the original two BF16 limbs."""
    if query.ndim != 3 or query.dtype != torch.float32 or not query.is_cuda or not query.numel():
        raise ValueError("expected CUDA FP32 [batch, heads, latent] query")
    batch, heads, width = query.shape
    packed = torch.empty((batch, 2 * heads, width), device=query.device, dtype=torch.bfloat16)
    block = 256
    _store_probability_parts[(triton.cdiv(query.numel(), block),)](
        query, packed, packed, query, query.numel(), width, heads, False, False,
        0, 0, 0, *query.stride(), True, block, num_warps=4,
    )
    return packed


def combine_value_parts(high_av, low_av, *, packed_projection=False):
    """Sum two FP32 Value products and emit the original two BF16 projection limbs."""
    packed = low_av is None
    if packed_projection and not packed:
        raise ValueError("packed projection expects the packed Value products")
    if packed:
        if high_av.ndim != 3 or high_av.shape[1] % 2:
            raise ValueError("packed Value products require matching high and low head rows")
        low_av = high_av
    if any(x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous()
           for x in (high_av, low_av)) or high_av.shape != low_av.shape or high_av.device != low_av.device:
        raise ValueError("Value products require matching contiguous CUDA FP32 storage")
    if packed_projection:
        batch, rows, width = high_av.shape
        high = torch.empty((rows // 2, 2 * batch, width), device=high_av.device, dtype=torch.bfloat16)
        low = high
        count = batch * (rows // 2) * width
        batch_span = (rows // 2) * width
    elif packed:
        batch, rows, width = high_av.shape
        high = torch.empty((batch, rows // 2, width), device=high_av.device, dtype=torch.bfloat16)
        low = torch.empty_like(high)
        count = high.numel()
        batch_span = (rows // 2) * width
    else:
        high = torch.empty_like(high_av, dtype=torch.bfloat16)
        low = torch.empty_like(high)
        count = high.numel()
        batch_span = 0
    block = 256
    _combine_value_parts[(triton.cdiv(count, block),)](
        high_av, low_av, high, low, count, batch_span, batch if packed_projection else 0,
        width if packed_projection else 0,
        block, num_warps=4,
    )
    return high, None if packed_projection else low


def combine_projected_values(base_high, base_low, stage_high, stage_low):
    """Merge four FP32 readouts with the original pairwise addition and BF16 cast."""
    parts = tuple(x.transpose(0, 1) for x in (base_high, base_low, stage_high, stage_low))
    first = parts[0]
    if any(x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous()
           or x.shape != first.shape or x.device != first.device for x in parts):
        raise ValueError("projected values must use matching head-major CUDA FP32 storage")
    output = torch.empty_like(first, dtype=torch.bfloat16)
    block = 64
    _combine_projected_values[(triton.cdiv(first.numel(), block),)](
        *parts, output, first.numel(), 0, block, num_warps=4, enable_fp_fusion=False,
    )
    if output.shape[1] == 1:
        return output.view(1, output.shape[0], 1, output.shape[2])
    return output.transpose(0, 1).unsqueeze(2)


def combine_packed_projected_values(base, stage):
    """Match original branch order over two [heads, 2*batch, content] products."""
    if (base.ndim != 3 or base.shape[1] % 2 or base.shape != stage.shape
            or any(x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous()
                   or x.device != base.device for x in (base, stage))):
        raise ValueError("packed projections must have matching contiguous CUDA FP32 rows")
    heads, rows, width = base.shape
    batch = rows // 2
    output = torch.empty((heads, batch, width), device=base.device, dtype=torch.bfloat16)
    block = 64
    _combine_projected_values[(triton.cdiv(output.numel(), block),)](
        base, base, stage, stage, output, output.numel(), batch * width,
        block, num_warps=4, enable_fp_fusion=False,
    )
    if batch == 1:
        return output.view(1, heads, 1, width)
    return output.transpose(0, 1).unsqueeze(2)
