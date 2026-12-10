"""Small model components shared by the reference implementations."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


# This is the backend used by the formal training code.  Compilation is kept
# at module scope so one process compiles once and all physical layers reuse it.
_compiled_flex_attention = torch.compile(flex_attention, dynamic=False)


def _flex_dispatch(query,key,value,*,block_mask,scale):
    if query.is_cuda and torch.is_inference_mode_enabled():
        from ..inference_compiler import compiled_flex_attention
        return compiled_flex_attention(query,key,value,block_mask=block_mask,scale=scale)
    return _compiled_flex_attention(query,key,value,block_mask=block_mask,scale=scale)


def _flex_mask(mapping,batch,q_length,k_length,query):
    if query.is_cuda and torch.is_inference_mode_enabled():
        from ..inference_compiler import compiled_block_mask
        return compiled_block_mask(mapping,batch=batch,query_length=q_length,
                                   key_length=k_length,device=query.device)
    return create_block_mask(mapping,B=batch,H=None,Q_LEN=q_length,KV_LEN=k_length,
                             device=query.device,_compile=query.is_cuda)


def needs_reference_mask(segment_ids,backend):
    return not (backend=="flex" and segment_ids.is_cuda and torch.is_inference_mode_enabled())


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return value.to(dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_length: int, base: float = 10_000.0) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("rotary dimension must be even")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_length = max_length

    def forward(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if positions.max().item() >= self.max_length:
            raise ValueError("position exceeds configured context_length")
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        embedding = torch.cat((angles, angles), dim=-1)
        return embedding.cos().to(dtype)[:, None], embedding.sin().to(dtype)[:, None]


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos + rotate_half(x) * sin


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden_width: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden_width, bias=False)
        self.up = nn.Linear(width, hidden_width, bias=False)
        self.down = nn.Linear(hidden_width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def split_heads(x: Tensor, heads: int, dim: int) -> Tensor:
    batch, length, _ = x.shape
    return x.view(batch, length, heads, dim).transpose(1, 2)


def causal_document_mask(
    segment_ids: Tensor,
    *,
    query_length: int | None = None,
    key_segment_ids: Tensor | None = None,
    key_positions: Tensor | None = None,
    query_positions: Tensor | None = None,
) -> Tensor:
    """Return ``[B,1,Q,K]`` same-document causal legality."""
    key_segment_ids = segment_ids if key_segment_ids is None else key_segment_ids
    query_length = segment_ids.shape[1] if query_length is None else query_length
    query_segment_ids = segment_ids[:, -query_length:]
    key_length = key_segment_ids.shape[1]
    if query_positions is None:
        query_positions = torch.arange(
            segment_ids.shape[1] - query_length, segment_ids.shape[1],
            device=segment_ids.device,
        )
    if key_positions is None:
        key_positions = torch.arange(key_length, device=segment_ids.device)
    causal = key_positions[None, :] <= query_positions[:, None]
    same_document = query_segment_ids[:, :, None] == key_segment_ids[:, None, :]
    return (causal[None] & same_document)[:, None]


def attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    legal: Tensor | None,
    *,
    scale_dim: int,
    backend: str = "reference",
    segment_ids: Tensor | None = None,
    window: int | None = None,
) -> Tensor:
    """Document-causal attention with reference, SDPA, or FlexAttention.

    ``flex`` is the production path used by the formal training implementation.
    It does not materialize the quadratic score tensor.  ``reference`` retains
    the FP32 oracle used for correctness tests.
    """
    key = key.to(query.dtype)
    value = value.to(query.dtype)
    scale = scale_dim ** -0.5
    if backend == "flex":
        if segment_ids is None:
            raise ValueError("FlexAttention requires packed-document segment_ids")
        batch, key_length = segment_ids.shape
        query_length = query.shape[-2]
        if key.shape[-2] != key_length or query_length != key_length:
            raise ValueError("standard FlexAttention requires aligned Q/K history")

        def causal_document(batch_index, _head, query_index, key_index):
            allowed = (key_index <= query_index) & (
                segment_ids[batch_index, query_index]
                == segment_ids[batch_index, key_index]
            )
            if window is not None:
                allowed = allowed & (key_index > query_index - window)
            return allowed

        block_mask = _flex_mask(causal_document,batch,query_length,key_length,query)
        query, key = _pad_qk(query, key)
        return _flex_dispatch(
            query, key, value, block_mask=block_mask, scale=scale
        )
    if backend == "sdpa":
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=legal, dropout_p=0.0, scale=scale
        )
    if backend != "reference":
        raise ValueError(f"unsupported attention backend: {backend}")
    score = query.float() @ key.float().transpose(-2, -1)
    score = score * scale
    return (score.masked_fill(~legal, -torch.inf).softmax(-1) @ value.float()).to(query.dtype)


def _pad_qk(query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
    """Pad the score width to a power of two accepted efficiently by Flex."""
    width = query.shape[-1]
    padded = max(16, 1 << (width - 1).bit_length())
    if padded == width:
        return query, key
    return F.pad(query, (0, padded - width)), F.pad(key, (0, padded - width))


def joint_global_local_attention(
    query: Tensor,
    global_key: Tensor,
    global_value: Tensor,
    local_key: Tensor,
    local_value: Tensor,
    segment_ids: Tensor,
    *,
    window: int,
    scale_dim: int,
    backend: str,
) -> Tensor:
    """One softmax over full R1 history and overlapping current-loop Local-W.

    The source index mapping exactly preserves the formal E77-E/E75 semantics:
    global slots occupy ``[0,T)`` and local slots occupy ``[T,2T)``.  The same
    token may therefore occur twice and is intentionally not deduplicated.
    """
    source_length = segment_ids.shape[1]
    query_length = query.shape[-2]
    global_length = global_key.shape[-2]
    local_length = local_key.shape[-2]
    if global_length != source_length or local_length != source_length:
        raise ValueError("joint global/local training expects full aligned histories")
    key = torch.cat((global_key, local_key), dim=-2).to(query.dtype)
    value = torch.cat((global_value, local_value), dim=-2).to(query.dtype)
    scale = scale_dim ** -0.5

    if backend == "flex":
        batch = segment_ids.shape[0]

        def global_local_mask(batch_index, _head, query_index, source_index):
            is_local = source_index >= source_length
            key_index = source_index - is_local * source_length
            allowed = (key_index <= query_index) & (
                segment_ids[batch_index, query_index]
                == segment_ids[batch_index, key_index]
            )
            return allowed & ((~is_local) | (key_index > query_index - window))

        block_mask = _flex_mask(global_local_mask,batch,query_length,2*source_length,query)
        query, key = _pad_qk(query, key)
        return _flex_dispatch(
            query, key, value, block_mask=block_mask, scale=scale
        )

    query_positions = torch.arange(source_length, device=query.device)[:, None]
    source_positions = torch.arange(source_length, device=query.device)
    key_positions = torch.cat((source_positions, source_positions))[None]
    is_local = torch.arange(2 * source_length, device=query.device)[None] >= source_length
    legal = key_positions <= query_positions
    legal = legal & (~is_local | (key_positions > query_positions - window))
    key_segments = torch.cat((segment_ids, segment_ids), dim=1)
    legal = legal[None, None] & (
        segment_ids[:, :, None] == key_segments[:, None, :]
    )[:, None]
    if backend == "sdpa":
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=legal, dropout_p=0.0, scale=scale
        )
    if backend != "reference":
        raise ValueError(f"unsupported attention backend: {backend}")
    score = query.float() @ key.float().transpose(-2, -1) * scale
    return (score.masked_fill(~legal, -torch.inf).softmax(-1) @ value.float()).to(query.dtype)


class JointLatentBank(nn.Module):
    """One normalized latent writer with separate K/V decoders."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        heads: int,
        head_dim: int,
        eps: float,
        *,
        decoder_only: bool = False,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.heads = heads
        self.head_dim = head_dim
        self.decoder_only = decoder_only
        if not decoder_only:
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.norm = RMSNorm(rank, eps)
        self.up_k = nn.Linear(rank, hidden_size, bias=False)
        self.up_v = nn.Linear(rank, hidden_size, bias=False)

    def write(self, hidden: Tensor) -> Tensor:
        if self.decoder_only:
            raise RuntimeError("decoder-only latent bank cannot write")
        return self.norm(self.down(hidden))

    def decode(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        return (
            split_heads(self.up_k(latent), self.heads, self.head_dim),
            split_heads(self.up_v(latent), self.heads, self.head_dim),
        )
