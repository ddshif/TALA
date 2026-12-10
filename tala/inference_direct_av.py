"""Blocked compressed Value reduction with identical geometry at fixed capacity."""

import torch
import triton
import triton.language as tl


@triton.jit
def _read_value_block(
    PROB, HISTORY, OUT, batch_index, row, feature, position, length, visible,
    rows: tl.constexpr, width: tl.constexpr, history_batch_stride: tl.constexpr,
    row_tile: tl.constexpr, feature_tile: tl.constexpr, position_tile: tl.constexpr,
    position_blocks: tl.constexpr,
):
    output = tl.full((row_tile, feature_tile), 0.0, tl.float32)
    for split in range(position_blocks):
        j = split * position_tile + position
        keep = (j < length) & (j < visible)
        p = tl.load(PROB + (batch_index * rows + row[:, None]) * length + j[None, :],
                    (row[:, None] < rows) & keep[None, :], 0)
        h = tl.load(HISTORY + batch_index * history_batch_stride + j[:, None] * width + feature[None, :],
                    keep[:, None] & (feature[None, :] < width), 0)
        output = tl.dot(p, h, output)
    offset = (batch_index * rows + row[:, None]) * width + feature[None, :]
    tl.store(OUT + offset, output, (row[:, None] < rows) & (feature[None, :] < width))


@triton.jit(do_not_specialize=["length"])
def _blocked_value_products(
    PROB, BASE, STAGE, BASE_OUT, STAGE_OUT, CURSOR, length,
    rows: tl.constexpr, base_width: tl.constexpr, stage_width: tl.constexpr,
    base_stride: tl.constexpr, stage_stride: tl.constexpr,
    base_tiles: tl.constexpr, row_tile: tl.constexpr, feature_tile: tl.constexpr,
    position_tile: tl.constexpr, position_blocks: tl.constexpr, has_cursor: tl.constexpr,
):
    batch_index, row_group, feature_group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = row_group * row_tile + tl.arange(0, row_tile)
    position = tl.arange(0, position_tile)
    visible = tl.load(CURSOR).to(tl.int32) + 1 if has_cursor else length
    if feature_group < base_tiles:
        feature = feature_group * feature_tile + tl.arange(0, feature_tile)
        _read_value_block(PROB, BASE, BASE_OUT, batch_index, row, feature, position, length, visible,
                          rows, base_width, base_stride, row_tile, feature_tile, position_tile,
                          position_blocks)
    else:
        feature = (feature_group - base_tiles) * feature_tile + tl.arange(0, feature_tile)
        _read_value_block(PROB, STAGE, STAGE_OUT, batch_index, row, feature, position, length, visible,
                          rows, stage_width, stage_stride, row_tile, feature_tile, position_tile,
                          position_blocks)


def blocked_value_products(probability, base, stage, device_position=None):
    """Return the two FP32 products from packed BF16 probability rows."""
    if (not probability.is_cuda or probability.dtype != torch.bfloat16 or
            probability.ndim != 3 or not probability.is_contiguous()):
        raise ValueError("blocked Value reduction requires contiguous CUDA BF16 probability rows")
    batch, rows, length = probability.shape
    if not 1 <= length <= 4096 or rows % 2:
        raise ValueError("unsupported packed probability geometry")
    for history in (base, stage):
        if (history.ndim != 3 or history.shape[:2] != (batch, length)
                or history.dtype != probability.dtype or history.device != probability.device
                or history.stride(-2) != history.shape[-1] or history.stride(-1) != 1):
            raise ValueError("blocked Value reduction requires row-contiguous branch histories")
    if device_position is not None and (
        device_position.device != probability.device or device_position.numel() != 1
        or device_position.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected one device cursor")
    base_width, stage_width = base.shape[-1], stage.shape[-1]
    base_out = torch.empty((batch, rows, base_width), device=probability.device, dtype=torch.float32)
    stage_out = torch.empty((batch, rows, stage_width), device=probability.device, dtype=torch.float32)
    row_tile, feature_tile, position_tile = 16, 64, 64
    base_tiles = triton.cdiv(base_width, feature_tile)
    _blocked_value_products[(batch, triton.cdiv(rows, row_tile),
                             base_tiles + triton.cdiv(stage_width, feature_tile))](
        probability, base, stage, base_out, stage_out,
        probability if device_position is None else device_position, length, rows, base_width, stage_width,
        base.stride(0), stage.stride(0), base_tiles, row_tile, feature_tile, position_tile,
        triton.cdiv(triton.next_power_of_2(length), position_tile), device_position is not None,
        num_warps=4, num_stages=2, enable_fp_fusion=False,
    )
    return base_out, stage_out
