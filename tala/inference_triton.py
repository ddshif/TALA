"""Experimental independent-pool SM80 split-K reader.

Each CTA attends one group of heads to a contiguous slice. The Stage and Base
logits enter the same online softmax. Partial values use unnormalized FP32 sums.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _split_read(Q0, Q1, QP, C0, C1, CP, U0, U1, M, L, LENGTH,
                N, H: tl.constexpr, R0: tl.constexpr, R1: tl.constexpr,
                P: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr, BP: tl.constexpr,
                STR0: tl.constexpr, STR1: tl.constexpr, STRP: tl.constexpr,
                NS: tl.constexpr, BLOCK_H: tl.constexpr, TILE: tl.constexpr,
                SPAN: tl.constexpr, SCALE: tl.constexpr, DEVICE_LENGTH: tl.constexpr):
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
        score = tl.dot(q0, tl.trans(c0)) + tl.dot(qp, tl.trans(cp))
        if R1 > 0:
            c1 = tl.load(C1 + batch * STR1 + t[:, None] * R1 + r1[None, :],
                         (t[:, None] < active) & (r1[None, :] < R1), 0)
            score += tl.dot(q1, tl.trans(c1))
        score = tl.where(t[None, :] < active, score * SCALE, -float("inf"))
        new_m = tl.maximum(m, tl.max(score, 1))
        decay = tl.exp(m - new_m)
        weights = tl.exp(score - new_m[:, None])
        z = z * decay + tl.sum(weights, 1)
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


def triton_absorbed(query, position, latents, codecs, *, scale, span=256, fused_merge=False,
                    device_position=None, return_state=False):
    """SM80 BF16 contractions with FP32 score and split normalization."""
    if len(latents) not in (1, 2) or query.shape[2] != 1:
        raise ValueError("expected one query and one or two latent pools")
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
    for latent, codec in zip(latents, codecs):
        if codec.up_k.bias is not None or codec.up_v.bias is not None:
            raise ValueError("biased codecs are unsupported")
        queries.append(torch.einsum("bhd,hdr->bhr", content, codec.up_k.weight.reshape(h, content.shape[-1], -1)).contiguous())
        value_weights.append(codec.up_v.weight.reshape(h, content.shape[-1], latent.shape[-1]))
    a = latents[0]
    d = latents[1] if len(latents) == 2 else a
    r0, r1 = a.shape[-1], d.shape[-1] if len(latents) == 2 else 0
    splits = triton.cdiv(n, span)
    dims = b, h, splits
    maxima = torch.empty(dims, device=query.device, dtype=torch.float32)
    denominators = torch.empty_like(maxima)
    u0 = torch.empty((*dims, r0), device=query.device, dtype=torch.float32)
    u1 = torch.empty((*dims, r1), device=query.device, dtype=torch.float32) if r1 else u0
    tile = 16 if r0 >= 512 else 32
    _split_read[(b, triton.cdiv(h, 16), splits)](
        queries[0], queries[-1], pos_query, a, d, position, u0, u1, maxima, denominators,
        device_position if device_position is not None else maxima,
        n, h, r0, r1, p, max(16, triton.next_power_of_2(r0)), max(16, triton.next_power_of_2(r1)),
        max(16, triton.next_power_of_2(p)), a.stride(0), d.stride(0), position.stride(0),
        splits, 16, tile, span, scale, device_position is not None,num_warps=4,num_stages=1)
    if fused_merge:
        y0 = torch.empty((b,h,r0),device=query.device,dtype=torch.bfloat16)
        y1 = torch.empty((b,h,r1),device=query.device,dtype=torch.bfloat16) if r1 else y0
        blocks = triton.cdiv(r0,32)
        _merge_splits[(b*h,blocks+triton.cdiv(r1,32))](
            u0,u1,maxima,denominators,y0,y1,splits,triton.next_power_of_2(splits),
            r0,r1,32,blocks,num_warps=4)
        reduced = [y0,y1] if r1 else [y0]
    else:
        factor = (maxima - maxima.amax(-1, keepdim=True)).exp()
        total = (factor * denominators).sum(-1, keepdim=True)
        partials = [u0, u1] if r1 else [u0]
        reduced = [((factor[...,None]*part).sum(-2)/total).to(torch.bfloat16) for part in partials]
    output = sum(torch.einsum("bhr,hdr->bhd", value, weights)
                 for value, weights in zip(reduced,value_weights,strict=True))
    if return_state:
        max_score = maxima.amax(-1,keepdim=True)
        mass = ((maxima-max_score).exp()*denominators).sum(-1,keepdim=True)
        return output.float().unsqueeze(-2),max_score+mass.log()
    return output.unsqueeze(-2).to(query.dtype)
