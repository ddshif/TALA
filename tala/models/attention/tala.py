"""Readable reference implementation of Token-Anchored Latent Attention.

This module deliberately preserves the parameter hierarchy used by the
authoritative uniform tied implementation.  That makes a strict state-dict conversion
unnecessary for the default uniform, tied TALA model.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ...config import TALAConfig
from ..components import (
    JointLatentBank,
    apply_rope,
    attention,
    causal_document_mask,
    needs_reference_mask,
)


class TALAReferenceAttention(nn.Module):
    """TALA content memory for one physical layer.

    Base latents are written once at each group boundary during recursion 1.
    Every layer has its own Base K/V decoders.  Stage projection parameters are
    tied across recursions, while the Stage latent tensor is freshly written at
    every execution.  Base and current Stage decoded content are added before
    a single causal softmax.
    """

    def __init__(self, cfg: TALAConfig, layer_index: int) -> None:
        super().__init__()
        if cfg.architecture != "tala":
            raise ValueError("TALAReferenceAttention requires architecture='tala'")
        self.cfg = cfg
        self.layer_index = layer_index
        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_heads * (cfg.head_dim + cfg.position_dim),
            bias=False,
        )
        self.position_k = nn.Linear(cfg.hidden_size, cfg.position_dim, bias=False)
        owner = layer_index % cfg.group_span == 0
        self.banks = nn.ModuleDict({
            "1": JointLatentBank(
                cfg.hidden_size,
                cfg.base_width,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                decoder_only=not owner,
            )
        })
        if cfg.tied_stage:
            self.stage_shared = JointLatentBank(
                cfg.hidden_size,
                cfg.stage_width,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )
            self.r1_stage = None
        else:
            self.stage_shared = None
            first_width = cfg.stage_widths[0]
            self.r1_stage = (
                JointLatentBank(
                    cfg.hidden_size,
                    first_width,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )
                if first_width > 0 else None
            )
            for recursion, width in enumerate(cfg.stage_widths[1:], 2):
                if width <= 0:
                    continue
                self.banks[str(recursion)] = JointLatentBank(
                    cfg.hidden_size,
                    width,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )

    def _stage_bank(self, recursion: int) -> JointLatentBank | None:
        if self.stage_shared is not None:
            return self.stage_shared
        if recursion == 1:
            return self.r1_stage
        return self.banks[str(recursion)] if str(recursion) in self.banks else None

    def _query(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch, length, self.cfg.num_heads, -1
        ).transpose(1, 2)
        content, position = query.split(
            (self.cfg.head_dim, self.cfg.position_dim), dim=-1
        )
        position = apply_rope(position, cos.to(query.dtype), sin.to(query.dtype))
        return torch.cat((content, position), dim=-1)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        segment_ids: Tensor,
        recursion: int,
        memory: dict[str, Any] | None,
        *,
        external_base: Tensor | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        memory = {} if memory is None else memory
        owner = self.layer_index % self.cfg.group_span == 0
        query = self._query(hidden, cos, sin)

        if recursion == 1:
            if owner:
                memory["c1"] = self.banks["1"].write(hidden)
            elif external_base is None:
                raise RuntimeError("missing causally earlier Base latent")
            else:
                memory["c1"] = external_base
            position = apply_rope(
                self.position_k(hidden).unsqueeze(1),
                cos.to(hidden.dtype),
                sin.to(hidden.dtype),
            )
            memory["kr1"] = position

        stage_bank = self._stage_bank(recursion)
        stage_key = f"s{recursion}" if recursion == 1 else f"c{recursion}"
        if stage_bank is not None:
            memory[stage_key] = stage_bank.write(hidden)

        base_k, base_v = self.banks["1"].decode(memory["c1"])
        if stage_bank is None:
            content_k, content_v = base_k, base_v
        else:
            stage_k, stage_v = stage_bank.decode(memory[stage_key])
            content_k = base_k + stage_k
            content_v = base_v + stage_v
        positional_k = memory["kr1"].expand(-1, self.cfg.num_heads, -1, -1)
        key = torch.cat((content_k, positional_k), dim=-1)
        legal = (causal_document_mask(segment_ids)
                 if needs_reference_mask(segment_ids,self.cfg.backend) else None)
        heads = attention(
            query,
            key,
            content_v,
            legal,
            scale_dim=self.cfg.head_dim + self.cfg.position_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
        )

        if trace is not None:
            trace.append({
                "layer": self.layer_index + 1,
                "recursion": recursion,
                "base_owner": owner,
                "base_group_span": self.cfg.group_span,
                "base_key": "c1",
                "stage_key": stage_key if stage_bank is not None else None,
                "single_softmax": True,
                "stage_parameter_tied": self.cfg.tied_stage,
                "stage_state_tied": False,
            })
        batch, _, length, _ = heads.shape
        return heads.transpose(1, 2).reshape(batch, length, -1), memory
