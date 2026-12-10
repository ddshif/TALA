"""Readable reference attention paths for the paper's looped baselines."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ...baseline_config import BaselineConfig
from ..components import (
    JointLatentBank,
    apply_rope,
    attention,
    causal_document_mask,
    needs_reference_mask,
    joint_global_local_attention,
    split_heads,
)


class DenseContentBank(nn.Module):
    """Tied dense K/V writer executed separately at every recursion."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.heads = cfg.num_heads
        self.head_dim = cfg.head_dim

    def write(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        return (
            split_heads(self.k_proj(hidden), self.heads, self.head_dim),
            split_heads(self.v_proj(hidden), self.heads, self.head_dim),
        )


class UntiedLTCodec(nn.Module):
    """Recursion-specific LT-MLA Down/K-Up/V-Up projections."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        rank = int(cfg.latent_width or 0)
        self.down = nn.Linear(cfg.hidden_size, rank, bias=False)
        self.up_k = nn.Linear(rank, cfg.hidden_size, bias=False)
        self.up_v = nn.Linear(rank, cfg.hidden_size, bias=False)


def _joint_global_local_attention(
    query: Tensor,
    global_key: Tensor,
    global_value: Tensor,
    local_key: Tensor,
    local_value: Tensor,
    segment_ids: Tensor,
    *,
    window: int,
    scale_dim: int,
    backend: str = "reference",
) -> Tensor:
    """One normalized softmax over global and overlapping local slots."""
    return joint_global_local_attention(
        query,
        global_key,
        global_value,
        local_key,
        local_value,
        segment_ids,
        window=window,
        scale_dim=scale_dim,
        backend=backend,
    )


class BaselineReferenceAttention(nn.Module):
    """One physical layer of vanilla-LT, LT-MLA, LPT-MLA, or LPT+SWA."""

    def __init__(self, cfg: BaselineConfig, layer_index: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_index = layer_index
        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_heads * (cfg.head_dim + cfg.position_dim),
            bias=False,
        )
        self.position_k = nn.Linear(cfg.hidden_size, cfg.position_dim, bias=False)
        if cfg.architecture == "vanilla_lt":
            self.dense = DenseContentBank(cfg)
        elif cfg.architecture == "lt_mla" and not cfg.tied_memory:
            self.content_norm = nn.Parameter(torch.ones(int(cfg.latent_width or 0)))
            self.codecs = nn.ModuleList(
                UntiedLTCodec(cfg) for _ in range(cfg.recursions)
            )
        else:
            key = "shared" if cfg.architecture == "lt_mla" else "1"
            self.banks = nn.ModuleDict({
                key: JointLatentBank(
                    cfg.hidden_size,
                    int(cfg.latent_width or 0),
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
            })

    def _query(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch, length, self.cfg.num_heads, -1
        ).transpose(1, 2)
        content, position = query.split(
            (self.cfg.head_dim, self.cfg.position_dim), dim=-1
        )
        return torch.cat(
            (content, apply_rope(position, cos.to(query.dtype), sin.to(query.dtype))),
            dim=-1,
        )

    def _position(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        return apply_rope(
            self.position_k(hidden).unsqueeze(1),
            cos.to(hidden.dtype),
            sin.to(hidden.dtype),
        )

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        segment_ids: Tensor,
        recursion: int,
        memory: dict[str, Any] | None,
        *,
        trace: list[dict[str, Any]] | None = None,
        **_: Any,
    ) -> tuple[Tensor, dict[str, Any]]:
        memory = {} if memory is None else memory
        query = self._query(hidden, cos, sin)
        architecture = self.cfg.architecture
        scale_dim = self.cfg.head_dim + self.cfg.position_dim

        if architecture == "vanilla_lt":
            key, value = self.dense.write(hidden)
            memory[f"k{recursion}"] = key
            memory[f"v{recursion}"] = value
            if recursion == 1:
                memory["kr1"] = self._position(hidden, cos, sin)
            position = memory["kr1"].expand(-1, self.cfg.num_heads, -1, -1)
            key = torch.cat((key, position), dim=-1)
            legal = (causal_document_mask(segment_ids)
                     if needs_reference_mask(segment_ids,self.cfg.backend) else None)
            heads = attention(
                query, key, value, legal, scale_dim=scale_dim,
                backend=self.cfg.backend, segment_ids=segment_ids,
            )
            written = [f"k{recursion}", f"v{recursion}"]
        elif architecture == "lt_mla":
            if self.cfg.tied_memory:
                bank = self.banks["shared"]
                latent = bank.write(hidden)
            else:
                codec = self.codecs[recursion - 1]
                latent = codec.down(hidden)
                normalized = latent.float()
                normalized = normalized * torch.rsqrt(
                    normalized.square().mean(-1, keepdim=True)
                    + self.cfg.rms_norm_eps
                )
                latent = normalized.to(latent.dtype) * self.content_norm
            memory[f"c{recursion}"] = latent
            memory[f"kr{recursion}"] = self._position(hidden, cos, sin)
            if self.cfg.tied_memory:
                key, value = bank.decode(latent)
            else:
                key = split_heads(
                    codec.up_k(latent), self.cfg.num_heads, self.cfg.head_dim
                )
                value = split_heads(
                    codec.up_v(latent), self.cfg.num_heads, self.cfg.head_dim
                )
            position = memory[f"kr{recursion}"].expand(
                -1, self.cfg.num_heads, -1, -1
            )
            legal = (causal_document_mask(segment_ids)
                     if needs_reference_mask(segment_ids,self.cfg.backend) else None)
            heads = attention(
                query, torch.cat((key, position), dim=-1), value, legal,
                scale_dim=scale_dim, backend=self.cfg.backend,
                segment_ids=segment_ids,
            )
            written = [f"c{recursion}", f"kr{recursion}"]
        else:
            bank = self.banks["1"]
            if recursion == 1:
                memory["c1"] = bank.write(hidden)
                memory["kr1"] = self._position(hidden, cos, sin)
            global_key, global_value = bank.decode(memory["c1"])
            global_position = memory["kr1"].expand(
                -1, self.cfg.num_heads, -1, -1
            )
            if architecture == "lpt_mla" or recursion == 1:
                legal = (causal_document_mask(segment_ids)
                         if needs_reference_mask(segment_ids,self.cfg.backend) else None)
                heads = attention(
                    query,
                    torch.cat((global_key, global_position), dim=-1),
                    global_value,
                    legal,
                    scale_dim=scale_dim, backend=self.cfg.backend,
                    segment_ids=segment_ids,
                )
                written = ["c1", "kr1"] if recursion == 1 else []
            else:
                local_latent = bank.write(hidden)
                local_key, local_value = bank.decode(local_latent)
                local_position = self._position(hidden, cos, sin).expand(
                    -1, self.cfg.num_heads, -1, -1
                )
                heads = _joint_global_local_attention(
                    query,
                    torch.cat((global_key, global_position), dim=-1),
                    global_value,
                    torch.cat((local_key, local_position), dim=-1),
                    local_value,
                    segment_ids,
                    window=int(self.cfg.local_window or 0),
                    scale_dim=scale_dim,
                    backend=self.cfg.backend,
                )
                written = [f"local_kv{recursion}", f"local_kr{recursion}"]

        if trace is not None:
            trace.append({
                "architecture": architecture,
                "layer": self.layer_index + 1,
                "recursion": recursion,
                "written_banks": written,
                "source_slots_per_history_position": (
                    2 if architecture == "lpt_mla_swa" and recursion > 1 else 1
                ),
                "softmaxes": 1,
                "local_window": (
                    self.cfg.local_window
                    if architecture == "lpt_mla_swa" and recursion > 1 else None
                ),
            })
        batch, _, length, _ = heads.shape
        return heads.transpose(1, 2).reshape(batch, length, -1), memory
