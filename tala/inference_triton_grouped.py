"""Experimental independent-pool SM80 split-K reader.

Each CTA attends one group of heads to a contiguous slice. The Stage and Base
logits enter the same online softmax. Partial values use unnormalized FP32 sums.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _compensated_dot(a, b, accumulator):
    rounded = a.to(tl.bfloat16)
    tail = (a - rounded.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(tail, b, tl.dot(rounded, b, accumulator))


@triton.jit(do_not_specialize=["N"])
def _split_read(Q0, Q1, QP, C0, C1, CP, U0, U1, M, L, LENGTH,
                N, H: tl.constexpr, R0: tl.constexpr, R1: tl.constexpr,
                P: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr, BP: tl.constexpr,
                STR0: tl.constexpr, STR1: tl.constexpr, STRP: tl.constexpr,
                NS: tl.constexpr, BLOCK_H: tl.constexpr, TILE: tl.constexpr,
                SPAN: tl.constexpr, SCALE: tl.constexpr, DEVICE_LENGTH: tl.constexpr,
                PRECISE_SCORES: tl.constexpr, PRECISE_VALUES: tl.constexpr):
    batch, head_group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    heads = head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    r0 = tl.arange(0, B0)
    r1 = tl.arange(0, B1)
    rp = tl.arange(0, BP)
    q0 = tl.load(Q0 + (batch * H + heads[:, None]) * R0 + r0[None, :],
                 (heads[:, None] < H) & (r0[None, :] < R0), 0)
    qp = tl.load(QP + (batch * H + heads[:, None]) * P + rp[None, :],
                 (heads[:, None] < H) & (rp[None, :] < P), 0)
    if R1 > 0:
        q1 = tl.load(Q1 + (batch * H + heads[:, None]) * R1 + r1[None, :],
                     (heads[:, None] < H) & (r1[None, :] < R1), 0)
    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    z = tl.full((BLOCK_H,), 0.0, tl.float32)
    u0 = tl.full((BLOCK_H, B0), 0.0, tl.float32)
    u1 = tl.full((BLOCK_H, B1), 0.0, tl.float32)
    active = tl.load(LENGTH)+1 if DEVICE_LENGTH else N
    for i in range(tl.cdiv(tl.maximum(0,tl.minimum(SPAN, active - split * SPAN)), TILE)):
        t = split * SPAN + i * TILE + tl.arange(0, TILE)
        c0 = tl.load(C0 + batch * STR0 + t[:, None] * R0 + r0[None, :],
                     (t[:, None] < active) & (r0[None, :] < R0), 0)
        cp = tl.load(CP + batch * STRP + t[:, None] * P + rp[None, :],
                     (t[:, None] < active) & (rp[None, :] < P), 0)
        score = tl.dot(qp, tl.trans(cp))
        if PRECISE_SCORES:
            score = _compensated_dot(q0, tl.trans(c0), score)
        else:
            score = score + tl.dot(q0, tl.trans(c0))
        if R1 > 0:
            c1 = tl.load(C1 + batch * STR1 + t[:, None] * R1 + r1[None, :],
                         (t[:, None] < active) & (r1[None, :] < R1), 0)
            if PRECISE_SCORES:
                score = _compensated_dot(q1, tl.trans(c1), score)
            else:
                score += tl.dot(q1, tl.trans(c1))
        score = tl.where(t[None, :] < active, score * SCALE, -float("inf"))
        new_m = tl.maximum(m, tl.max(score, 1))
        decay = tl.exp(m - new_m)
        weights = tl.exp(score - new_m[:, None])
        z = z * decay + tl.sum(weights, 1)
        if PRECISE_VALUES:
            u0 = _compensated_dot(weights, c0, u0 * decay[:, None])
            if R1 > 0:
                u1 = _compensated_dot(weights, c1, u1 * decay[:, None])
        else:
            u0 = tl.dot(weights.to(tl.bfloat16), c0, u0 * decay[:, None])
            if R1 > 0:
                u1 = tl.dot(weights.to(tl.bfloat16), c1, u1 * decay[:, None])
        m = new_m
    offset = (batch * H + heads) * NS + split
    tl.store(M + offset, m, heads < H)
    tl.store(L + offset, z, heads < H)
    tl.store(U0 + offset[:, None] * R0 + r0[None, :], u0,
             (heads[:, None] < H) & (r0[None, :] < R0))
    if R1 > 0:
        tl.store(U1 + offset[:, None] * R1 + r1[None, :], u1,
                 (heads[:, None] < H) & (r1[None, :] < R1))


@triton.jit
def _merge_splits(U0,U1,M,L,Y0,Y1,NS:tl.constexpr, BS:tl.constexpr,
                  R0:tl.constexpr,R1:tl.constexpr,BR:tl.constexpr,NR0:tl.constexpr):
    head = tl.program_id(0)
    block = tl.program_id(1)
    split = tl.arange(0,BS)
    offsets = head*NS+split
    m = tl.load(M+offsets,split<NS,-float("inf"))
    l = tl.load(L+offsets,split<NS,0.)
    factors = tl.exp(m-tl.max(m,0))
    normalization = tl.sum(l*factors,0)
    if block<NR0:
        rank = block*BR+tl.arange(0,BR)
        partial = tl.load(U0+offsets[:,None]*R0+rank[None,:],
                          (split[:,None]<NS)&(rank[None,:]<R0),0.)
        value = tl.sum(partial*factors[:,None],0)/normalization
        tl.store(Y0+head*R0+rank,value,rank<R0)
    elif R1>0:
        rank = (block-NR0)*BR+tl.arange(0,BR)
        partial = tl.load(U1+offsets[:,None]*R1+rank[None,:],
                          (split[:,None]<NS)&(rank[None,:]<R1),0.)
        value = tl.sum(partial*factors[:,None],0)/normalization
        tl.store(Y1+head*R1+rank,value,rank<R1)


def _project_bf16(x, weight):
    """BF16 operands and FP32 output with no promoted persistent copy of weight."""
    return torch.bmm(x.transpose(0, 1), weight, out_dtype=torch.float32).transpose(0, 1)


def _project_fp32_input(x, weight):
    hi = x.to(torch.bfloat16)
    low = (x - hi.float()).to(torch.bfloat16)
    return _project_bf16(hi, weight) + _project_bf16(low, weight)


def split_shape(n, b, h, width, *, span=256, group_heads=16, adapt=False, workspace_limit_bytes=256 * 2**20):
    """Select a power-of-two split span with an explicit FP32 partial budget."""
    if adapt and b >= 4:
        workspace_splits = (8 * 2**20) // (4 * b * h * (width + 2))
        cta_splits = triton.cdiv(108, b * triton.cdiv(h, group_heads))
        target_splits = max(workspace_splits, cta_splits, 1)
        span = min(2048, max(span, triton.next_power_of_2(triton.cdiv(n, target_splits))))
    n_splits = triton.cdiv(n, span)
    workspace_bytes = 4 * b * h * n_splits * (width + 2)
    if adapt and workspace_bytes > workspace_limit_bytes:
        raise ValueError(f"WORKSPACE_POLICY_LIMIT: split-KV partials {workspace_bytes} bytes; cap={workspace_limit_bytes}")
    return span, n_splits, workspace_bytes


def triton_absorbed(query, position, latents, codecs, *, scale, span=256, fused_merge=False,
                    device_position=None, return_state=False, compensated=False, packed_weights=None,
                    bound_split_workspace=False, projection="native", group_heads=16, sequence_tile=None,
                    kernel_observation=None, workspace_limit_bytes=256 * 2**20):
    """SM80 BF16 contractions with FP32 score and split normalization."""
    if len(latents) not in (1, 2) or query.shape[2] != 1:
        raise ValueError("expected one query and one or two latent pools")
    if projection not in {"native", "fp32_query", "fp32_full"}:
        raise ValueError(f"unsupported absorbed projection mode: {projection}")
    if projection != "native" and (compensated or packed_weights is not None):
        raise ValueError("BF16-operand projection modes use the original weights")
    if group_heads not in {16, 32}:
        raise ValueError("SM80 Tensor Core head groups must be 16 or 32")
    if any(x.dtype != torch.bfloat16 or x.stride(-1) != 1 or x.stride(-2) != x.shape[-1]
           for x in (*latents, position)):
        raise ValueError("Triton path requires BF16 row-contiguous cache tensors")
    b, h, _, _ = query.shape
    p = position.shape[-1]
    n = position.shape[-2]
    if not n:
        raise ValueError("history must include the current token")
    content = query[..., :-p].squeeze(-2).to(torch.bfloat16)
    pos_query = query[..., -p:].squeeze(-2).to(torch.bfloat16).contiguous()
    queries, value_weights = [], []
    if compensated:
        content = content.float()
    for index, (latent, codec) in enumerate(zip(latents, codecs, strict=True)):
        if codec.up_k.bias is not None or codec.up_v.bias is not None:
            raise ValueError("biased codecs are unsupported")
        if packed_weights is not None:
            key_weight, value_weight = packed_weights[index]
        else:
            key_weight = codec.up_k.weight.reshape(h, content.shape[-1], -1)
            value_weight = codec.up_v.weight.reshape(h, content.shape[-1], latent.shape[-1])
        if projection == "native":
            absorbed_query = torch.einsum("bhd,hdr->bhr", content, key_weight.to(content.dtype))
        else:
            absorbed_query = _project_bf16(content, key_weight)
        queries.append(absorbed_query.contiguous())
        value_weights.append(value_weight.to(content.dtype))
    a = latents[0]
    d = latents[1] if len(latents) == 2 else a
    r0, r1 = a.shape[-1], d.shape[-1] if len(latents) == 2 else 0
    span, splits, partial_bytes = split_shape(
        n, b, h, r0 + r1, span=span, group_heads=group_heads, adapt=bound_split_workspace,
        workspace_limit_bytes=workspace_limit_bytes
    )
    dims = b, h, splits
    maxima = torch.empty(dims, device=query.device, dtype=torch.float32)
    denominators = torch.empty_like(maxima)
    u0 = torch.empty((*dims, r0), device=query.device, dtype=torch.float32)
    u1 = torch.empty((*dims, r1), device=query.device, dtype=torch.float32) if r1 else u0
    tile = sequence_tile or (16 if r0 >= 512 else 32)
    if tile not in {16, 32, 64} or span < tile or span % tile:
        raise ValueError("split span must be evenly divided into Tensor Core tiles")
    warp_count = 8 if group_heads == 32 or (compensated and r0 > 1024) else 4
    precise_scores = compensated or projection != "native"
    precise_values = compensated or projection == "fp32_full"
    compiled = _split_read[(b, triton.cdiv(h, group_heads), splits)](
        queries[0], queries[-1], pos_query, a, d, position, u0, u1, maxima, denominators,
        device_position if device_position is not None else maxima,
        n, h, r0, r1, p, max(16, triton.next_power_of_2(r0)), max(16, triton.next_power_of_2(r1)),
        max(16, triton.next_power_of_2(p)), a.stride(0), d.stride(0), position.stride(0),
        splits, group_heads, tile, span, scale, device_position is not None,
        precise_scores, precise_values, num_warps=warp_count, num_stages=1)
    if kernel_observation is not None:
        ptx = compiled.asm["ptx"]
        has_mma = "mma.sync" in ptx
        kernel_observation.update(
            split_span=span, splits=splits, group_heads=group_heads, tile=tile,
            warps=warp_count, split_partial_bytes=partial_bytes,
            cuda_shared_bytes=compiled.metadata.shared, registers_per_thread=compiled.n_regs,
            register_spills=compiled.n_spills, tensor_core_mma_in_ptx=has_mma,
        )
    if fused_merge:
        dtype = torch.float32 if precise_values else torch.bfloat16
        y0 = torch.empty((b,h,r0),device=query.device,dtype=dtype)
        y1 = torch.empty((b,h,r1),device=query.device,dtype=dtype) if r1 else y0
        blocks = triton.cdiv(r0,32)
        _merge_splits[(b*h,blocks+triton.cdiv(r1,32))](
            u0,u1,maxima,denominators,y0,y1,splits,triton.next_power_of_2(splits),
            r0,r1,32,blocks,num_warps=4)
        reduced = [y0,y1] if r1 else [y0]
    else:
        factor = (maxima - maxima.amax(-1, keepdim=True)).exp()
        total = (factor * denominators).sum(-1, keepdim=True)
        partials = [u0, u1] if r1 else [u0]
        dtype = torch.float32 if precise_values else torch.bfloat16
        reduced = [((factor[...,None]*part).sum(-2)/total).to(dtype) for part in partials]
    if projection == "fp32_full":
        output = sum(_project_fp32_input(value, weights.transpose(-1, -2))
                     for value, weights in zip(reduced, value_weights, strict=True))
    else:
        output = sum(torch.einsum("bhr,hdr->bhd", value, weights)
                     for value, weights in zip(reduced, value_weights, strict=True))
    if return_state:
        max_score = maxima.amax(-1,keepdim=True)
        mass = ((maxima-max_score).exp()*denominators).sum(-1,keepdim=True)
        return output.float().unsqueeze(-2),max_score+mass.log()
    return output.unsqueeze(-2).to(query.dtype)
