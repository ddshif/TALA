"""Score-only grouped Tensor Core pass with bounded live feature tiles."""

import torch
import triton
import triton.language as tl

from .inference_triton_grouped import _compensated_dot


@triton.jit
def _score_terms(Q, C, head, token, batch, n, accumulator, H: tl.constexpr, R: tl.constexpr,
                 STRIDE_C: tl.constexpr, TILE_R: tl.constexpr, COMPENSATED: tl.constexpr):
    for offset in range(tl.cdiv(R, TILE_R)):
        r = offset * TILE_R + tl.arange(0, TILE_R)
        q = tl.load(Q + (batch * H + head[:, None]) * R + r[None, :],
                    (head[:, None] < H) & (r[None, :] < R), 0)
        c = tl.load(C + batch * STRIDE_C + token[:, None] * R + r[None, :],
                    (token[:, None] < n) & (r[None, :] < R), 0)
        if COMPENSATED:
            accumulator = _compensated_dot(q, tl.trans(c), accumulator)
        else:
            accumulator = tl.dot(q, tl.trans(c), accumulator)
    return accumulator


@triton.jit(do_not_specialize=["N"])
def _grouped_scores(Q0, Q1, QP, C0, C1, CP, Y,
                    N, H: tl.constexpr, R0: tl.constexpr, R1: tl.constexpr, P: tl.constexpr,
                    STR0: tl.constexpr, STR1: tl.constexpr, STRP: tl.constexpr,
                    HEADS: tl.constexpr, TILE_T: tl.constexpr, TILE_R: tl.constexpr,
                    COMPENSATED: tl.constexpr):
    batch, group, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = group * HEADS + tl.arange(0, HEADS)
    token = tile * TILE_T + tl.arange(0, TILE_T)
    result = tl.full((HEADS, TILE_T), 0.0, tl.float32)
    result = _score_terms(QP, CP, head, token, batch, N, result, H, P, STRP, 32, False)
    result = _score_terms(Q0, C0, head, token, batch, N, result, H, R0, STR0, TILE_R, COMPENSATED)
    if R1:
        result = _score_terms(Q1, C1, head, token, batch, N, result, H, R1, STR1, TILE_R, COMPENSATED)
    tl.store(Y + (batch * H + head[:, None]) * N + token[None, :], result,
             (head[:, None] < H) & (token[None, :] < N))


def grouped_scores(queries, qpos, latents, pos, *, compensated, tile=64, kernel_observation=None):
    """Compute the additive score in source-position tiles before one softmax."""
    if any(x.stride(-1) != 1 or x.stride(-2) != x.shape[-1] for x in (*latents, pos)):
        raise ValueError("grouped score kernel requires row-contiguous cache tensors")
    batch, heads, _ = queries[0].shape
    length = pos.shape[-2]
    width0 = latents[0].shape[-1]
    width1 = latents[1].shape[-1] if len(latents) == 2 else 0
    more = latents[-1]
    out = torch.empty((batch, heads, length), dtype=torch.float32, device=pos.device)
    compiled = _grouped_scores[(batch, triton.cdiv(heads, 32), triton.cdiv(length, tile))](
        queries[0].contiguous(), queries[-1].contiguous(), qpos.contiguous(),
        latents[0], more, pos, out, length, heads, width0, width1, pos.shape[-1],
        latents[0].stride(0), more.stride(0), pos.stride(0), 32, tile, 128, compensated,
        num_warps=4, num_stages=2,
    )
    if kernel_observation is not None:
        kernel_observation.update(
            group_heads=32, tile=tile, feature_tile=128,
            cuda_shared_bytes=compiled.metadata.shared, registers_per_thread=compiled.n_regs,
            register_spills=compiled.n_spills, tensor_core_mma_in_ptx="mma.sync" in compiled.asm["ptx"],
        )
    return out
