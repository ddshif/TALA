"""SM80 grouped Base score and aggregation with disjoint per-group capacity."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .inference_compact import CompactBankBudgetError


BLOCK_M = 16
BLOCK_N = 64
BLOCK_K = 32
WORKSPACE_LIMIT = 256 << 20


@dataclass
class HeterogeneousBaseBank:
    bank: torch.Tensor
    descriptors: torch.Tensor
    score_tiles: torch.Tensor
    value_tiles: torch.Tensor
    score_blocks: tuple
    bank_spans: tuple
    score_elements: int
    workspace_bound: int

    def tensors(self):
        return dict(compact_heterogeneous_bank=self.bank, compact_gemm_descriptors=self.descriptors,
                    compact_beta_tiles=self.score_tiles, compact_value_tiles=self.value_tiles)


def _tile_order(group, rows, columns, tiles):
    tiles.extend((group, m, n) for m in range(triton.cdiv(rows, BLOCK_M))
                 for n in range(triton.cdiv(columns, BLOCK_N)))


def heterogeneous_resource_bounds(plan, heads, capacity, width, stage_width, workspace_reserve):
    """Pure planning counterpart of the actual flat score schedule and sequential Stage lifetimes."""
    flat_scores = largest_stage = score_tiles = value_tiles = group_count = 0
    for block, columns in plan:
        requests = block[-1].batch_end - block[0].batch_start
        splits = (capacity + (256 if requests == 1 else 512) - 1) // (256 if requests == 1 else 512)
        largest_stage = max(largest_stage, 4 * requests * heads * (
            capacity + splits * (stage_width + 2) + stage_width + 1))
        for group in block:
            rows = (group.batch_end-group.batch_start)*heads
            types = group.active_ids.numel()
            flat_scores += rows*columns
            score_tiles += ((rows+BLOCK_M-1)//BLOCK_M)*((types+BLOCK_N-1)//BLOCK_N)
            value_tiles += ((rows+BLOCK_M-1)//BLOCK_M)*((width+BLOCK_N-1)//BLOCK_N)
            group_count += 1
    batch = plan[-1][0][-1].batch_end
    vectors = 16 * batch * heads * (width+stage_width+32)
    return dict(score_elements=flat_scores,
                workspace_bytes=4*flat_scores+largest_stage+vectors+(16<<20)+workspace_reserve,
                schedule_bytes=4*(6*group_count+3*(score_tiles+value_tiles)))


def prepare_heterogeneous_bank(dictionary, plan, heads, dynamic_bytes, capacity, stage_width, workspace_reserve,
                               memory_policy=None, plan_receipt=None,
                               reused_existing_bytes=0, transient_ids_bytes=0):
    """Freeze K/V GEMM tiles from visible types and reserved suffix capacity."""
    width = dictionary.shape[1]
    descriptors, score_tiles, value_tiles, spans = [], [], [], []
    blocks = []
    bank_rows = flat_scores = largest_stage = 0
    for block, stage_columns in plan:
        stage_requests = block[-1].batch_end - block[0].batch_start
        block_spans = []
        blocks.append((flat_scores, stage_requests, stage_columns))
        split_count = triton.cdiv(capacity, 256 if stage_requests == 1 else 512)
        largest_stage = max(largest_stage, 4 * stage_requests * heads * (
            capacity + split_count * (stage_width + 2) + stage_width + 1
        ))
        for group in block:
            types = group.active_ids.numel()
            count = group.batch_end - group.batch_start
            rows = count * heads
            index = len(descriptors)
            descriptors.append((group.batch_start * heads, rows, flat_scores, types, bank_rows, stage_columns))
            _tile_order(index, rows, types, score_tiles)
            _tile_order(index, rows, width, value_tiles)
            block_spans.append((bank_rows, bank_rows + types))
            bank_rows += types
            flat_scores += rows * stage_columns
        spans.append(tuple(block_spans))
    batch = plan[-1][0][-1].batch_end
    metadata = 4 * (6*len(descriptors) + 3*(len(score_tiles)+len(value_tiles)))
    base_allowance = batch * capacity * width * dictionary.element_size()
    if dynamic_bytes + metadata > base_allowance:
        raise CompactBankBudgetError("heterogeneous schedule exceeds the positional Base allowance", gather_fits=True)
    # The grouped FP32 score arena becomes mass after each Stage QK consumer.
    # The largest Stage partials are sequential. The vector allowance includes
    # the FP32 arguments, layout packing, results and readout staging.
    vectors = 16 * batch * heads * (width + stage_width + 32)
    workspace = 4 * flat_scores + largest_stage + vectors + (16 << 20) + workspace_reserve
    limit = WORKSPACE_LIMIT if memory_policy is None else memory_policy.decode_workspace_cap_bytes
    if workspace > limit:
        raise CompactBankBudgetError(f"WORKSPACE_POLICY_LIMIT: heterogeneous scratch {workspace} bytes; cap={limit}",
                                     gather_fits=True)
    if memory_policy is not None and memory_policy.profile == "throughput_budgeted":
        new_persistent_bytes = dynamic_bytes + metadata - reused_existing_bytes
        if new_persistent_bytes < 0:
            raise ValueError("METADATA_ACCOUNTING_FAIL: reused metadata exceeds final dynamic bound")
        receipt = memory_policy.check_total_estimate(dictionary.device,
            additional_persistent_bytes=new_persistent_bytes,
            additional_transient_bytes=transient_ids_bytes, workspace_bytes=workspace)
        receipt.update(final_dynamic_bound_bytes=dynamic_bytes + metadata,
                       reused_existing_metadata_bytes=reused_existing_bytes,
                       prepare_ids_transient_bytes=transient_ids_bytes)
        if plan_receipt is not None:
            plan_receipt.update(receipt, schedule_bytes=metadata)

    device = dictionary.device
    ids = torch.cat([group.active_ids for block, _ in plan for group in block])
    bank = dictionary.index_select(0, ids)
    tensors = [torch.tensor(rows, device=device, dtype=torch.int32)
               for rows in (descriptors, score_tiles, value_tiles)]
    return HeterogeneousBaseBank(bank, *tensors, tuple(blocks), tuple(spans), flat_scores, workspace)


@triton.jit
def _grouped_products(LHS, BANK, OUT, DESC, SCHEDULE,
                      WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      SCORE: tl.constexpr, COMPENSATED: tl.constexpr):
    tile = tl.program_id(0)
    descriptor = DESC + tl.load(SCHEDULE + 3*tile) * 6
    mt = tl.load(SCHEDULE + 3*tile+1)
    nt = tl.load(SCHEDULE + 3*tile+2)
    row_base = tl.load(descriptor)
    rows = tl.load(descriptor+1)
    score_base = tl.load(descriptor+2)
    count = tl.load(descriptor+3)
    dictionary_base = tl.load(descriptor+4)
    score_stride = tl.load(descriptor+5)
    m = mt*BM + tl.arange(0, BM)
    n = nt*BN + tl.arange(0, BN)
    kr = tl.arange(0, BK)
    hi_acc = tl.full((BM, BN), 0., tl.float32)
    if COMPENSATED:
        lo_acc = tl.full((BM, BN), 0., tl.float32)
    extent = WIDTH if SCORE else count
    for chunk in range(tl.cdiv(extent, BK)):
        k = chunk*BK + kr
        if SCORE:
            lhs = tl.load(LHS + (row_base+m[:, None])*WIDTH+k[None, :],
                          (m[:, None] < rows) & (k[None, :] < WIDTH), other=0)
            rhs = tl.load(BANK + (dictionary_base+n[None, :])*WIDTH+k[:, None],
                          (n[None, :] < count) & (k[:, None] < WIDTH), other=0)
        else:
            lhs = tl.load(LHS + score_base+m[:, None]*score_stride+k[None, :],
                          (m[:, None] < rows) & (k[None, :] < count), other=0)
            rhs = tl.load(BANK + (dictionary_base+k[:, None])*WIDTH+n[None, :],
                          (k[:, None] < count) & (n[None, :] < WIDTH), other=0)
        hi = lhs.to(tl.bfloat16)
        hi_acc = tl.dot(hi, rhs, hi_acc)
        if COMPENSATED:
            lo = (lhs.to(tl.float32)-hi.to(tl.float32)).to(tl.bfloat16)
            lo_acc = tl.dot(lo, rhs, lo_acc)
    value = hi_acc + lo_acc if COMPENSATED else hi_acc
    if SCORE:
        tl.store(OUT + score_base+m[:, None]*score_stride+n[None, :], value,
                 (m[:, None] < rows) & (n[None, :] < count))
    else:
        tl.store(OUT + (row_base+m[:, None])*WIDTH+n[None, :], value,
                 (m[:, None] < rows) & (n[None, :] < WIDTH))


def grouped_base_products(left, plan, *, score, compensated, output_shape=None):
    """One flat launch. Padded Stage columns never become logical dictionary rows."""
    if not left.is_cuda or plan.bank.dtype != torch.bfloat16:
        raise ValueError("heterogeneous Base products require CUDA BF16 dictionary rows")
    if not left.is_contiguous():
        left = left.contiguous()
    if score:
        shape = (plan.score_elements,)
        schedule = plan.score_tiles
    else:
        if output_shape is None:
            raise ValueError("a grouped Base value product requires its output shape")
        shape = output_shape
        schedule = plan.value_tiles
    result = torch.empty(shape, device=left.device, dtype=torch.float32)
    _grouped_products[(schedule.shape[0],)](
        left, plan.bank, result, plan.descriptors, schedule, plan.bank.shape[1],
        BLOCK_M, BLOCK_N, BLOCK_K, score, compensated, num_warps=4, num_stages=2,
    )
    return result
