"""Frozen token-only Base and eager exact token factoring."""
from dataclasses import dataclass

import torch

from .inference_memory_policy import workspace_limit


FIXED_LIMIT = 128 * 2**20
WORKSPACE_LIMIT = 256 * 2**20
TOKEN_MAJOR_REORDER_LIMIT = 32 * 2**20
COMPACT_BACKENDS = {
    "compact_factored", "batch_factored", "segmented_factored", "batch_factored_fused",
    "batch_factored_tc", "batch_factored_fused_tc",
    "batch_factored_fused_reuse", "batch_factored_fused_reuse_tc",
    "batch_factored_fused_reuse_tile64_tc",
    "batch_factored_fused_reuse_bf16_tc",
    "batch_factored_fused_parallel_tc", "batch_factored_fused_parallel_bf16_tc",
    "batch_factored_fused_parallel_bf16_stage_tc", "batch_factored_fused_parallel_bf16_output_tc",
    "batch_factored_fused_parallel_bf16_detmass_tc", "batch_factored_fused_parallel_bf16_stage_detmass_tc",
    "batch_factored_fused_parallel_bf16_stage_tokenmajor_tc",
    "batch_factored_fused_parallel_bf16_stage_tokenmajor_bucketed_tc",
    "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_tc",
    "batch_factored_fused_parallel_bf16_stage_tokenmajor_bucketed_rank_tail_tc",
    "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_tc",
    "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_split_groups_tc",
}


def base_writer(model, architecture):
    """Resolve only builders with a token-only, model-global Base."""
    if architecture == "tala" and model.config.group_span == model.config.num_layers:
        first = model.layers[0]
        return first.attention.banks["1"], first.attn_in_norm
    if architecture == "nonloop_tala":
        return model.base_writer, None
    raise ValueError("compact Base requires a token-only, model-global writer")


def writer_input(model, tokens, norm):
    x = model.embedding(tokens)
    return x if norm is None else norm(x)


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def writer_signature(model, writer, norm):
    modules = (model.embedding, writer) if norm is None else (model.embedding, norm, writer)
    return (
        id(model),
        bool(getattr(model, "_fp32_residual", False)),
        tuple(
            (id(p), p.data_ptr(), _version(p), p.dtype, p.device)
            for module in modules
            for p in module.parameters()
        ),
    )


@torch.inference_mode()
def build_dictionary(model, architecture, *, chunk=1024):
    """Use the actual writer and its original rounding. One table per decoder."""
    if model.training or chunk < 1:
        raise ValueError("dictionary build requires a frozen eval model and positive chunk size")
    writer, norm = base_writer(model, architecture)
    size = model.embedding.num_embeddings
    table = None
    for start in range(0, size, chunk):
        ids = torch.arange(start, min(size, start + chunk), device=model.embedding.weight.device)
        rows = writer.write(writer_input(model, ids[None], norm))[0]
        if table is None:
            if size * rows.shape[-1] * rows.element_size() > FIXED_LIMIT:
                raise ValueError("static Base dictionary exceeds the 128 MiB budget")
            table = rows.new_empty((size, rows.shape[-1]))
        table[start:start + len(rows)].copy_(rows)
    return table


@dataclass
class TypeMassIndex:
    """Read-only prefix CSR and one incremental reverse link per generated position."""

    positions: torch.Tensor | None
    prefix_length: int
    offsets: torch.Tensor
    tail_head: torch.Tensor
    tail_next: torch.Tensor
    type_order: torch.Tensor | None = None

    @classmethod
    def prefill(cls, slots, active, capacity):
        batch, length = slots.shape
        types, positions = torch.sort(slots, dim=1, stable=True)
        boundaries = torch.arange(active + 1, device=slots.device, dtype=torch.int32)
        offsets = torch.searchsorted(types, boundaries[None].expand(batch, -1).contiguous(), out_int32=True)
        return cls(positions.int(), length, offsets, slots.new_full((batch, active), -1),
                   slots.new_full((batch, capacity - length), -1))

    def append(self, slots, position):
        types = slots.long()[:, None]
        previous = self.tail_head.gather(1, types)
        if isinstance(position, torch.Tensor):
            self.tail_next.index_copy_(1, position - self.prefix_length, previous)
            latest = position.int().expand_as(previous)
        else:
            self.tail_next[:, position - self.prefix_length].copy_(previous[:, 0])
            latest = torch.full_like(previous, position)
        self.tail_head.scatter_(1, types, latest)

    def tensors(self):
        tensors = dict(mass_prefix_offsets=self.offsets, mass_tail_head=self.tail_head,
                       mass_tail_next=self.tail_next)
        if self.positions is not None:
            tensors["mass_prefix_positions"] = self.positions
        if self.type_order is not None:
            tensors["mass_type_order"] = self.type_order
        return tensors


@dataclass
class TokenGroup:
    batch_start: int
    batch_end: int
    position_slots: torch.Tensor
    token_to_slot: torch.Tensor
    active_ids: torch.Tensor
    next_slot: torch.Tensor
    mass: TypeMassIndex | None = None
    base_bank: torch.Tensor | None = None

    @classmethod
    def prefill(cls, tokens, *, start, capacity, vocab_size, deterministic_mass=False,
                token_major_prefix=False, frequency_buckets=False):
        batch, length = tokens.shape
        types, inverse = tokens.flatten().unique(sorted=True, return_inverse=True)
        # Reserve enough slots for every legal remaining append. Unused slots
        # contain token zero, but receive no attention probability.
        max_slots = min(vocab_size, types.numel() + batch * (capacity - length))
        active_ids = torch.zeros(max_slots, dtype=torch.int32, device=tokens.device)
        active_ids[:types.numel()].copy_(types)
        token_to_slot = active_ids.new_full((vocab_size,), -1)
        token_to_slot[types] = torch.arange(types.numel(), device=tokens.device, dtype=torch.int32)
        slots = active_ids.new_zeros((batch, capacity))
        slots[:, :length].copy_(inverse.view_as(tokens))
        next_slot = active_ids.new_tensor(types.numel())
        mass = TypeMassIndex.prefill(slots[:, :length].contiguous(), max_slots, capacity) if deterministic_mass else None
        if token_major_prefix:
            prefix = slots[:, :length]
            prefix.copy_(prefix.gather(1, mass.positions.long()))
            if frequency_buckets:
                counts = mass.offsets.diff(dim=1)
                mass.type_order = counts.argsort(dim=1, descending=True, stable=True).int()
        return cls(start, start + batch, slots, token_to_slot, active_ids, next_slot, mass)

    def append(self, ids, position):
        known = self.token_to_slot.index_select(0, ids)
        ranks = torch.arange(ids.numel(), device=ids.device)
        first = torch.where(ids[:, None] == ids[None, :], ranks[None, :], ids.numel()).amin(-1)
        insert = (known < 0) & (ranks == first)
        assigned = self.next_slot + insert.cumsum(0, dtype=torch.int32) - 1
        slots = torch.where(known < 0, assigned.index_select(0, first), known)
        # Duplicate destinations have identical token IDs and slot values.
        self.active_ids.index_copy_(0, slots.long(), ids.int())
        self.token_to_slot.index_copy_(0, ids, slots)
        if isinstance(position, torch.Tensor):
            self.position_slots.index_copy_(1, position, slots[:, None])
        else:
            self.position_slots[:, position].copy_(slots)
        self.next_slot.add_(insert.sum(dtype=torch.int32))
        if self.mass is not None:
            self.mass.append(slots, position)
        return slots, insert

    def tensors(self):
        tensors = dict(
            position_slots=self.position_slots,
            token_to_slot=self.token_to_slot,
            active_ids=self.active_ids,
            next_slot=self.next_slot,
        )
        if self.mass is not None:
            tensors.update(self.mass.tensors())
        return tensors


class CompactTokenIndex:
    """Per-request or sub-batch metadata with a stable slot per encountered type."""

    def __init__(self, tokens, *, capacity, vocab_size, group_size, deterministic_mass=False,
                 token_major_prefix=False, frequency_buckets=False):
        if not 1 <= group_size <= tokens.shape[0] or tokens.shape[1] > capacity:
            raise ValueError("invalid compact Base cache dimensions")
        if frequency_buckets and not token_major_prefix:
            raise ValueError("frequency buckets require a token-major prefix")
        self.groups = [
            TokenGroup.prefill(tokens[start:start + group_size], start=start,
                               capacity=capacity, vocab_size=vocab_size,
                               deterministic_mass=deterministic_mass or token_major_prefix,
                               token_major_prefix=token_major_prefix,
                               frequency_buckets=frequency_buckets)
            for start in range(0, len(tokens), group_size)
        ]
        self.token_major_prefix = token_major_prefix
        self.parallel_tables = None
        self.parallel_workspace = None
        self.heterogeneous = None
        self.mass_positions = None
        if deterministic_mass and not token_major_prefix:
            self.share_mass_positions()

    def reorder_prefix_banks(self, storage):
        """Reorder existing Stage and already-rotated Pos caches after causal prefill."""
        if not self.token_major_prefix:
            raise ValueError("bank reorder requires the token-major prefix layout")
        if any(key[-1] not in {"stage", "position"} for key in storage):
            raise ValueError("token-major prefill expects only compressed Stage and Pos banks")
        for group in self.groups:
            mass = group.mass
            if mass.positions is None:
                raise ValueError("prefix banks have already been reordered")
            length = mass.prefix_length
            for bank in storage.values():
                row_elements = bank[0, ..., 0, :].numel()
                row_bytes = length * (row_elements * bank.element_size() + 8)
                rows_per_tile = TOKEN_MAJOR_REORDER_LIMIT // row_bytes
                if not rows_per_tile:
                    raise ValueError("one complete prefix bank row exceeds the reorder workspace limit")
                prefix = bank[group.batch_start:group.batch_end, ..., :length, :]
                for begin in range(0, prefix.shape[0], rows_per_tile):
                    tile = prefix[begin:begin + rows_per_tile]
                    perm = mass.positions[begin:begin + tile.shape[0]].long()
                    shape = (tile.shape[0],) + (1,) * (tile.ndim - 3) + (length, 1)
                    tile.copy_(tile.gather(-2, perm.reshape(shape).expand_as(tile)))
            mass.positions = None

    def share_mass_positions(self):
        if self.token_major_prefix or self.groups[0].mass is None:
            return
        self.mass_positions = (self.groups[0].mass.positions if len(self.groups) == 1 else
                               torch.cat([group.mass.positions for group in self.groups]))
        for group in self.groups:
            group.mass.positions = self.mass_positions[group.batch_start:group.batch_end]

    def append(self, tokens, position, dictionary=None):
        for group in self.groups:
            ids = tokens[group.batch_start:group.batch_end, 0]
            slots, insert = group.append(ids, position)
            bank = group.base_bank
            if bank is not None:
                if dictionary is None:
                    raise ValueError("persistent Base bank requires the decoder dictionary")
                if dictionary.is_cuda:
                    from .inference_compact_triton import append_active_base_rows

                    append_active_base_rows(dictionary, bank, ids, slots, insert)
                else:
                    bank.index_copy_(0, slots[insert].long(), dictionary.index_select(0, ids[insert]))

    def tensors(self):
        tensors = {
            f"compact_{i}_{name}": tensor
            for i, group in enumerate(self.groups)
            for name, tensor in group.tensors().items()
        }
        if self.heterogeneous is not None:
            tensors.update(self.heterogeneous.tensors())
        elif self.parallel_tables is not None:
            tensors.update({f"compact_bank_{i}": table[2] for i,table in enumerate(self.parallel_tables)})
        return tensors

    def capture_checkpoint(self):
        """Save mutable metadata and at most one step of not-yet-used Base rows."""
        if self.parallel_tables is None:
            return [(tensor, tensor.clone()) for tensor in self.tensors().values()]
        starts = torch.stack([g.next_slot for g in self.groups]).tolist()
        mutable = []
        for group, start in zip(self.groups, starts, strict=True):
            mutable.extend((group.position_slots, group.active_ids, group.token_to_slot, group.next_slot))
            if group.mass is not None:
                mutable.extend((group.mass.tail_head, group.mass.tail_next))
            mutable.append(group.base_bank[start:start + group.batch_end - group.batch_start])
        return [(tensor, tensor.clone()) for tensor in mutable]


def _contract(left, right, *, compensated=True):
    """FP32 accumulation, optionally with a second BF16 residual product."""
    if not right.is_cuda or right.dtype != torch.bfloat16:
        return left.float() @ right.float()
    product = torch.mm if left.ndim == 2 else torch.bmm
    rounded = left.to(torch.bfloat16)
    result = product(rounded, right, out_dtype=torch.float32)
    if compensated and left.dtype != torch.bfloat16:
        tail = (left.float() - rounded.float()).to(torch.bfloat16)
        result.add_(product(tail, right, out_dtype=torch.float32))
    return result


def probabilities_and_mass(position_scores, base_scores, slots, scale, *, segmented=False, legal=None):
    """One common softmax. Scores are FP32 and use the original native scale."""
    if not segmented:
        combined = position_scores.add_(base_scores.gather(-1, slots)).mul_(scale)
        if legal is not None:
            combined.masked_fill_(~legal, -torch.inf)
            finite = legal.any(-1, keepdim=True)
            combined.masked_fill_(~finite, 0.)
        probs = combined.softmax(-1)
        if legal is not None:
            probs.masked_fill_(~legal, 0.)
        mass = torch.zeros_like(base_scores).scatter_add_(-1, slots, probs)
        return probs, mass
    # Max and mass per token type, followed by one normalizer over types.
    position_scores.mul_(scale)
    if legal is not None:
        position_scores.masked_fill_(~legal, -torch.inf)
    per_type_max = torch.full_like(base_scores, -torch.inf).scatter_reduce_(
        -1, slots, position_scores, reduce="amax", include_self=True
    )
    gathered_max = per_type_max.gather(-1, slots)
    residual = position_scores - gathered_max
    residual.masked_fill_(~gathered_max.isfinite(), -torch.inf)
    exp_residual = residual.exp_()
    sums = torch.zeros_like(base_scores).scatter_add_(-1, slots, exp_residual)
    scores = base_scores.mul_(scale).add_(per_type_max)
    largest = scores.amax(-1, keepdim=True)
    scores.sub_(torch.where(largest.isfinite(), largest, 0.)).exp_()
    denominator = (scores * sums).sum(-1, keepdim=True)
    scores.div_(torch.where(denominator > 0., denominator, 1.))
    return exp_residual.mul_(scores.gather(-1, slots)), scores.mul_(sums)


def workspace_bound(group_batch, heads, length, vocabulary_rows, base_width, *, segmented,
                    fused_stage_rank=None):
    """Conservative tensor workspace estimate; allocator peak is measured separately."""
    if fused_stage_rank is not None:
        span = 256 if group_batch == 1 else 512
        splits = (length + span - 1) // span
        per_position = 4 * group_batch * heads * (length + splits * (fused_stage_rank + 2))
    else:
        per_position = (40 if segmented else 28) * group_batch * heads * length
    per_type = (36 if segmented else 24) * group_batch * heads * vocabulary_rows
    active_table = 4 * vocabulary_rows * base_width
    return per_position + per_type + active_table + 12 * 2**20


def compact_step_tables(dictionary, index, *, heads, length, stage_width):
    """Share each gathered active dictionary across readers in one decode."""
    widths = [g.active_ids.numel() for g in index.groups]
    width = dictionary.shape[-1]
    table_bytes = width * dictionary.element_size()
    total_tables = sum(widths) * table_bytes
    peak = max(
        total_tables - count * table_bytes + workspace_bound(
            group.batch_end - group.batch_start, heads, length, count, width,
            segmented=False, fused_stage_rank=stage_width,
        )
        for count, group in zip(widths, index.groups, strict=True)
    )
    if peak > workspace_limit(index):
        raise ValueError(f"WORKSPACE_POLICY_LIMIT: shared active table needs {peak} bytes; cap={workspace_limit(index)}")
    return tuple(dictionary.index_select(0, group.active_ids) for group in index.groups)


def _group_blocks(groups, limit, split_groups):
    if not split_groups:
        return [groups[i:i + limit] for i in range(0, len(groups), limit)]
    blocks = []
    block, rows, largest = [], 0, 0
    for group in groups:
        width = group.active_ids.numel()
        padded = (len(block) + 1) * max(largest, width)
        if block and (len(block) == limit or 4 * padded > 5 * (rows + width)):
            blocks.append(block)
            block, rows, largest = [], 0, 0
        block.append(group)
        rows += width
        largest = max(largest, width)
    if block:
        blocks.append(block)
    return blocks


def parallel_group_plan(index, *, heads, length, base_width, stage_width, element_size,
                        group_limit=None, split_groups=False, workspace_reserve=0,
                        persistent=False, heterogeneous=False, dynamic_reserve_per_row=0, dynamic_reserve_bytes=0):
    """Choose a plan, preserving the compact profile and classifying persistent banks first."""
    policy = getattr(index, "memory_policy", None)
    if persistent and policy is not None and policy.profile == "throughput_budgeted":
        groups = index.groups
        limit = min(group_limit or len(groups), len(groups))
        last_error = None
        while limit:
            blocks = _group_blocks(groups, limit, split_groups)
            plan = tuple((block, max(g.active_ids.numel() for g in block)) for block in blocks)
            dynamic_bytes = _persistent_dynamic_bytes(
                index, plan, capacity=length, base_width=base_width, element_size=element_size,
                heterogeneous=heterogeneous, dynamic_reserve_per_row=dynamic_reserve_per_row,
                dynamic_reserve_bytes=dynamic_reserve_bytes)
            if heterogeneous:
                from .inference_compact_grouped import heterogeneous_resource_bounds
                details = heterogeneous_resource_bounds(plan, heads, length, base_width, stage_width,
                                                        workspace_reserve)
                allowance = groups[-1].batch_end * length * base_width * element_size
                if dynamic_bytes + details["schedule_bytes"] > allowance:
                    raise CompactBankBudgetError("DYNAMIC_BUDGET_FAIL: bank, indices and schedule exceed Base allowance",
                                                 gather_fits=True)
                scratch = details["workspace_bytes"]
            else:
                scratch = max(workspace_bound(block[-1].batch_end-block[0].batch_start, heads,
                    length, rows, base_width, segmented=False, fused_stage_rank=stage_width)
                    - 4 * rows * base_width for block, rows in plan) + workspace_reserve
            if scratch <= policy.decode_workspace_cap_bytes:
                index.memory_plan_receipt = dict(profile=policy.profile,
                    dynamic_base_bound_bytes=dynamic_bytes, workspace_bound_bytes=scratch,
                    workspace_cap_bytes=policy.decode_workspace_cap_bytes,
                    wave_requests=[block[-1].batch_end-block[0].batch_start for block, _ in plan],
                    wave_columns=[rows for _, rows in plan])
                return plan, scratch
            last_error = scratch
            limit //= 2
        raise CompactBankBudgetError(
            f"WORKSPACE_POLICY_LIMIT: no persistent plan; last scratch={last_error}; cap={policy.decode_workspace_cap_bytes}",
            gather_fits=False)
    groups = index.groups
    width = groups[0].batch_end - groups[0].batch_start
    tail = groups[-1].batch_end - groups[-1].batch_start != width
    full = groups[:-1] if tail else groups
    limit = min(group_limit or len(groups), len(groups))
    batch = groups[-1].batch_end
    final_vectors = 12 * batch * heads * (base_width + stage_width)
    tail_capacity = 0 if groups[0].mass is None else groups[0].mass.tail_next.shape[1]
    while limit:
        blocks = _group_blocks(full, limit, split_groups)
        if tail:
            blocks.append(groups[-1:])
        rows = [max(g.active_ids.numel() for g in block) for block in blocks]
        live_tables = sum(len(block) * u * base_width * element_size
                          for block, u in zip(blocks, rows, strict=True))
        live_slots = batch * length * 4
        scratch = max(
            workspace_bound(block[-1].batch_end - block[0].batch_start, heads, length, u, base_width,
                            segmented=False, fused_stage_rank=stage_width) - 4 * u * base_width
            for block, u in zip(blocks, rows, strict=True)
        )
        packing = max(len(block) * u * 8 for block, u in zip(blocks, rows, strict=True))
        packed_mass = 0
        if groups[0].mass is not None:
            bytes_per_type = 8 if groups[0].mass.type_order is None else 12
            extra = [(block[-1].batch_end - block[0].batch_start) * (bytes_per_type * u + 4 + 4 * tail_capacity)
                     for block, u in zip(blocks, rows, strict=True)]
            packed_mass = sum(extra)
            packing += max(extra)
        estimate = live_tables + live_slots + packed_mass + final_vectors + max(scratch, packing) + workspace_reserve
        if estimate <= workspace_limit(index):
            return tuple(zip(blocks, rows, strict=True)), estimate
        limit //= 2
    raise CompactBankBudgetError("parallel compact groups exceed the 256 MiB workspace budget", gather_fits=False)


def compact_parallel_tables(dictionary, index, *, heads, length, stage_width, group_limit=None,
                            split_groups=False, workspace_reserve=0):
    """Gather padded union tables and position indices once per decode step."""
    width = dictionary.shape[-1]
    plan, bound = parallel_group_plan(index, heads=heads, length=length, base_width=width,
                                      stage_width=stage_width, element_size=dictionary.element_size(),
                                      group_limit=group_limit, split_groups=split_groups,
                                      workspace_reserve=workspace_reserve)
    tables = []
    for block, rows in plan:
        ids = torch.stack([torch.nn.functional.pad(group.active_ids, (0, rows - group.active_ids.numel()))
                           for group in block])
        table = dictionary.index_select(0, ids.flatten()).view(len(block), rows, width)
        cut, slots, *mass = _parallel_metadata(index, block, rows, length)
        tables.append((cut, slots, table, *mass))
    return tuple(tables), bound


def _parallel_metadata(index, block, rows, length):
    slots = torch.cat([group.position_slots[:, :length] for group in block])
    cut = slice(block[0].batch_start, block[-1].batch_end)
    if block[0].mass is None:
        return cut, slots
    prefix_length = block[0].mass.prefix_length
    prefix_positions = prefix_length if index.token_major_prefix else index.mass_positions[cut]
    if block[0].mass.type_order is not None:
        orders = []
        for group in block:
            order = group.mass.type_order
            padding = torch.arange(order.shape[1], rows, device=order.device, dtype=order.dtype)
            orders.append(torch.cat((order, padding[None].expand(order.shape[0], -1)), dim=1))
        prefix_positions = (prefix_length, torch.cat(orders))
    offsets = torch.cat([torch.nn.functional.pad(g.mass.offsets, (0, rows - g.active_ids.numel()),
                                                 value=prefix_length) for g in block])
    tail_head = torch.cat([torch.nn.functional.pad(g.mass.tail_head, (0, rows - g.active_ids.numel()),
                                                    value=-1) for g in block])
    tail_next = torch.cat([g.mass.tail_next for g in block])
    return cut, slots, (prefix_positions, offsets, tail_head, tail_next)


def _bind_parallel_metadata(group, row_cut, slots, mass_index):
    group.position_slots = slots[row_cut]
    if mass_index:
        _, offsets, tail_head, tail_next = mass_index[0]
        group.mass.offsets = offsets[row_cut, :group.active_ids.numel()+1]
        group.mass.tail_head = tail_head[row_cut, :group.active_ids.numel()]
        group.mass.tail_next = tail_next[row_cut]
        if group.mass.type_order is not None:
            order = mass_index[0][0][1]
            group.mass.type_order = order[row_cut, :group.active_ids.numel()]


class CompactBankBudgetError(ValueError):
    """A computed compact memory bound failed before any bank allocation."""

    def __init__(self, message, *, gather_fits):
        super().__init__(message)
        self.gather_fits = gather_fits


def _persistent_dynamic_bytes(index, plan, *, capacity, base_width, element_size,
                              heterogeneous, dynamic_reserve_per_row=0, dynamic_reserve_bytes=0):
    """All replacement Base bank/index storage; no temporary Reader scratch."""
    width = base_width
    dynamic_bytes = 0
    for block, rows in plan:
        for group in block:
            count = group.batch_end - group.batch_start
            existing = (group.active_ids.numel() + group.token_to_slot.numel() + 1) * 4
            mass = group.mass
            if mass is not None:
                type_orders = rows if mass.type_order is not None else 0
                prefix_positions = mass.prefix_length if not index.token_major_prefix else 0
                existing += count * (2*rows + 1 + mass.tail_next.shape[1] + type_orders + prefix_positions) * 4
            bank_rows = group.active_ids.numel() if heterogeneous else rows
            requested = bank_rows*width*element_size + existing + count*(capacity*4 + dynamic_reserve_per_row)
            if requested > count * capacity * width * element_size:
                raise CompactBankBudgetError("persistent active Base table and indices exceed original positional Base bytes",
                                             gather_fits=True)
            dynamic_bytes += requested
    dynamic_bytes += dynamic_reserve_bytes
    if dynamic_bytes > index.groups[-1].batch_end * capacity * width * element_size:
        raise CompactBankBudgetError("persistent Base plan and decode cursor exceed original positional bytes",
                                     gather_fits=True)
    return dynamic_bytes


def prepare_parallel_bank(dictionary, index, *, heads, capacity, stage_width, group_limit=None,
                          split_groups=False, workspace_reserve=0, dynamic_reserve_per_row=0,
                          heterogeneous=False, dynamic_reserve_bytes=0):
    """Move padded R2 table and index storage into the positional Base allowance."""
    width = dictionary.shape[-1]
    element_size = dictionary.element_size()
    plan, _ = parallel_group_plan(index, heads=heads, length=capacity, base_width=width,
                                  stage_width=stage_width, element_size=element_size,
                                  group_limit=group_limit, split_groups=split_groups,
                                  workspace_reserve=workspace_reserve, persistent=True, heterogeneous=heterogeneous,
                                  dynamic_reserve_per_row=dynamic_reserve_per_row,
                                  dynamic_reserve_bytes=dynamic_reserve_bytes)
    dynamic_bytes = _persistent_dynamic_bytes(index, plan, capacity=capacity, base_width=width,
        element_size=element_size, heterogeneous=heterogeneous,
        dynamic_reserve_per_row=dynamic_reserve_per_row, dynamic_reserve_bytes=dynamic_reserve_bytes)
    if heterogeneous:
        from .inference_compact_grouped import prepare_heterogeneous_bank

        # These three storages are never replaced by packed metadata. The device
        # used-memory baseline already includes them. Other position/CSR/tail
        # storages are replaced and temporarily coexist, so do not subtract them.
        reused_existing_bytes = transient_ids_bytes = 0
        policy = getattr(index, "memory_policy", None)
        if policy is not None and policy.profile == "throughput_budgeted":
            from .inference_memory_policy import unique_storage_bytes
            reused_existing_bytes = unique_storage_bytes(
                tensor for group in index.groups
                for tensor in (group.token_to_slot, group.active_ids, group.next_slot))
            transient_ids_bytes = sum(group.active_ids.numel() * group.active_ids.element_size()
                                      for group in index.groups)
        index.heterogeneous = prepare_heterogeneous_bank(dictionary, plan, heads, dynamic_bytes,
                                                        capacity, stage_width, workspace_reserve,
                                                        memory_policy=getattr(index, "memory_policy", None),
                                                        plan_receipt=getattr(index, "memory_plan_receipt", None),
                                                        reused_existing_bytes=reused_existing_bytes,
                                                        transient_ids_bytes=transient_ids_bytes)
        tables = []
        for (block, rows), bank_spans in zip(plan, index.heterogeneous.bank_spans, strict=True):
            cut, slots, *mass_index = _parallel_metadata(index, block, rows, capacity)
            for group, (first, last) in zip(block, bank_spans, strict=True):
                row_cut = slice(group.batch_start - cut.start, group.batch_end - cut.start)
                group.base_bank = index.heterogeneous.bank[first:last]
                _bind_parallel_metadata(group, row_cut, slots, mass_index)
            tables.append((cut, slots, None, *mass_index))
        index.parallel_tables = tuple(tables)
        index.parallel_workspace = index.heterogeneous.workspace_bound
        return
    tables, bound = compact_parallel_tables(dictionary, index, heads=heads, length=capacity,
                                            stage_width=stage_width, group_limit=group_limit,
                                            split_groups=split_groups, workspace_reserve=workspace_reserve)
    for (block, _), (cut, slots, table, *mass_index) in zip(plan, tables, strict=True):
        for i, group in enumerate(block):
            row_cut = slice(group.batch_start - cut.start, group.batch_end - cut.start)
            group.base_bank = table[i]
            _bind_parallel_metadata(group, row_cut, slots, mass_index)
    index.parallel_tables = tables
    index.parallel_workspace = bound


def persistent_parallel_tables(index, length):
    """Expose current chronology with the original bank and live metadata views."""
    tables = index.parallel_tables
    if tables is None:
        raise ValueError("persistent Base tables must be initialized after prefill")
    if tables[0][1].shape[-1] == length:
        return tables
    return tuple((cut, slots[:, :length], table, *mass) for cut, slots, table, *mass in tables)


def _parallel_latent_sums(qb, qs, qp, stage, position, tables, *, scale, fused,
                          tile_tokens, compensated, stage_compensated, device_position, split_features, split_groups):
    base_outputs, stage_outputs = [], []
    heads = qb.shape[1]
    for cut, slots, table, *mass_index in tables:
        groups, active, width = table.shape
        count = cut.stop - cut.start
        query_rows = count * heads // groups
        packed_q = qb[cut].reshape(groups, query_rows, width)
        if split_groups and groups == 1:
            beta = _contract(packed_q[0], table[0].T, compensated=compensated)
        else:
            beta = _contract(packed_q, table.transpose(-1, -2), compensated=compensated)
        beta = beta.reshape(count, heads, active)
        if fused:
            from .inference_compact_triton import fused_stage_and_mass

            stage_sum, mass = fused_stage_and_mass(
                qs[cut], qp[cut], stage[cut], position[cut, 0], beta, slots, scale=scale,
                device_position=device_position, tile_tokens=tile_tokens, compensated=stage_compensated,
                mass_index=mass_index[0] if mass_index else None, split_features=split_features,
            )
        else:
            scores = _contract(qp[cut], position[cut, 0].transpose(-1, -2))
            scores.add_(_contract(qs[cut], stage[cut].transpose(-1, -2)))
            inverse = slots.long()[:, None, :].expand(-1, heads, -1)
            mask = None if device_position is None else (
                torch.arange(slots.shape[-1], device=slots.device) <= device_position)[None, None]
            probabilities, mass = probabilities_and_mass(scores, beta, inverse, scale, legal=mask)
            stage_sum = _contract(probabilities, stage[cut])
        if split_groups and groups == 1:
            base = _contract(mass.reshape(query_rows, active), table[0], compensated=compensated)
        else:
            base = _contract(mass.reshape(groups, query_rows, active), table, compensated=compensated)
        base_outputs.append(base.reshape(count, heads, width))
        stage_outputs.append(stage_sum)
    return torch.cat(base_outputs), torch.cat(stage_outputs)


def _heterogeneous_latent_sums(qb, qs, qp, stage, position, tables, bank, *, scale, tile_tokens,
                               compensated, stage_compensated, device_position, split_features,
                               grouped_compensation):
    from .inference_compact_grouped import grouped_base_products
    from .inference_compact_triton import fused_stage_and_mass

    score_compensated = compensated or grouped_compensation in ("score", "both")
    value_compensated = compensated or grouped_compensation in ("value", "both")
    scores = grouped_base_products(qb, bank, score=True, compensated=score_compensated)
    stage_outputs = []
    heads = qb.shape[1]
    for (cut, slots, _, *index), (offset, requests, columns) in zip(tables, bank.score_blocks, strict=True):
        beta = scores.narrow(0, offset, requests*heads*columns).view(requests, heads, columns)
        stage_sum, _ = fused_stage_and_mass(qs[cut], qp[cut], stage[cut], position[cut, 0], beta, slots,
            scale=scale, device_position=device_position, tile_tokens=tile_tokens,
            compensated=stage_compensated, mass_index=index[0] if index else None,
            split_features=split_features, reuse_beta=True)
        stage_outputs.append(stage_sum)
    base = grouped_base_products(scores, bank, score=False, compensated=value_compensated,
                                 output_shape=qb.shape)
    return base, torch.cat(stage_outputs)


def compact_factored_attention(query, position, dictionary, index, stage, codecs, *, scale,
                               segmented=False, legal=None, fused=False, tensor_core_project=False,
                               tile_tokens=32, compensated=True,
                               additional_compensation=None, device_position=None,
                               active_tables=None, parallel_tables=None, split_features=False, split_groups=False,
                               grouped_compensation=None):
    _, heads, _, _ = query.shape
    width = query.shape[-1] - position.shape[-1]
    length = position.shape[-2]
    if stage is not None and stage.shape[-2] != length:
        raise ValueError("Stage and position lengths do not match")
    if fused and (stage is None or segmented or legal is not None or not query.is_cuda):
        raise ValueError("fused compact attention requires CUDA Stage and independent unpadded requests")
    if parallel_tables is not None and (stage is None or segmented or legal is not None):
        raise ValueError("parallel compact groups require Stage and independent unpadded requests")
    base_codec, *stage_codecs = codecs
    if any(c.up_k.bias is not None or c.up_v.bias is not None for c in codecs):
        raise ValueError("compact Base currently requires bias-free projections")
    content = query[..., :width].squeeze(2)
    pos_query = query[..., width:].squeeze(2)

    def project(values, weight, *, use_compensation=compensated):
        return _contract(values.transpose(0, 1).contiguous(), weight,
                         compensated=use_compensation).transpose(0, 1)

    def project_query(codec):
        weight = codec.up_k.weight.reshape(heads, width, -1)
        if tensor_core_project:
            return project(content, weight)
        return torch.einsum("bhd,hdr->bhr", content.float(), weight.float())

    qb = project_query(base_codec)
    wb = base_codec.up_v.weight.reshape(heads, width, -1)
    if not tensor_core_project:
        wb = wb.float()
    if stage is not None:
        codec = stage_codecs[0]
        qs = project_query(codec)
        ws = codec.up_v.weight.reshape(heads, width, -1)
        if not tensor_core_project:
            ws = ws.float()
    if parallel_tables is not None:
        parameters = dict(scale=scale, tile_tokens=tile_tokens, compensated=compensated, device_position=device_position,
            stage_compensated=compensated or additional_compensation == "stage",
            split_features=split_features)
        if index.heterogeneous is not None:
            base_sum, stage_sum = _heterogeneous_latent_sums(
                qb, qs, pos_query, stage, position, parallel_tables, index.heterogeneous,
                grouped_compensation=grouped_compensation, **parameters)
        else:
            base_sum, stage_sum = _parallel_latent_sums(
                qb, qs, pos_query, stage, position, parallel_tables, fused=fused, split_groups=split_groups,
                **parameters)
        if tensor_core_project:
            output_compensation = compensated or additional_compensation == "output"
            output = project(base_sum, wb.transpose(1, 2), use_compensation=output_compensation)
            output.add_(project(stage_sum, ws.transpose(1, 2), use_compensation=output_compensation))
        else:
            output = torch.einsum("bhr,hdr->bhd", base_sum, wb).add_(torch.einsum("bhr,hdr->bhd", stage_sum, ws))
        return output.to(query.dtype).unsqueeze(2)
    results = []
    for i, group in enumerate(index.groups):
        cut = slice(group.batch_start, group.batch_end)
        n = group.batch_end - group.batch_start
        active = group.active_ids.numel()
        estimate = workspace_bound(n, heads, length, active, dictionary.shape[-1],
                                   segmented=segmented, fused_stage_rank=stage.shape[-1] if fused else None)
        if estimate > workspace_limit(index):
            raise ValueError(f"WORKSPACE_POLICY_LIMIT: compact reader needs {estimate} bytes; cap={workspace_limit(index)}")
        table = dictionary.index_select(0, group.active_ids) if active_tables is None else active_tables[i]
        beta = _contract(qb[cut].reshape(n * heads, -1), table.T,
                         compensated=compensated).view(n, heads, active)
        if fused:
            from .inference_compact_triton import fused_stage_and_mass
            stage_sum, mass = fused_stage_and_mass(
                qs[cut], pos_query[cut], stage[cut], position[cut, 0], beta,
                group.position_slots[:, :length], scale=scale, device_position=device_position,
                tile_tokens=tile_tokens, compensated=compensated,
            )
        else:
            z = _contract(pos_query[cut], position[cut, 0].transpose(-1, -2))
            if stage is not None:
                z.add_(_contract(qs[cut], stage[cut].transpose(-1, -2)))
            inverse = group.position_slots[:, :length].long()[:, None, :].expand(-1, heads, -1)
            if legal is None and device_position is not None:
                mask = (torch.arange(length, device=query.device) <= device_position)[None, None, :]
            else:
                mask = None if legal is None else legal.expand(query.shape[0], -1, -1)[cut]
            probabilities, mass = probabilities_and_mass(z, beta, inverse, scale,
                                                          segmented=segmented, legal=mask)
            if stage is not None:
                stage_sum = _contract(probabilities, stage[cut])
        base_sum = _contract(mass.reshape(n * heads, active), table,
                             compensated=compensated).view(n, heads, -1)
        if tensor_core_project:
            o = project(base_sum, wb.transpose(1, 2))
            if stage is not None:
                o.add_(project(stage_sum, ws.transpose(1, 2)))
        else:
            o = torch.einsum("bhr,hdr->bhd", base_sum, wb)
            if stage is not None:
                o.add_(torch.einsum("bhr,hdr->bhd", stage_sum, ws))
        results.append(o.to(query.dtype))
    return torch.cat(results, dim=0).unsqueeze(2)
