"""Selected-paper TALA+SWA reference path.

Later recursions retain both the complete recursion-1 global slots and the
current recursion's overlapping Local64 slots.  The two banks participate in
one normalized softmax; overlapping token positions are intentionally not
deduplicated.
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
    joint_global_local_attention,
)


def _joint_source_attention(
    query: Tensor,
    global_key: Tensor,
    global_value: Tensor,
    local_key: Tensor,
    local_value: Tensor,
    segment_ids: Tensor,
    *,
    window: int,
    scale_dim: int = 96,
    backend: str = "reference",
) -> Tensor:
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


class TALASWAReferenceAttention(nn.Module):
    def __init__(self, cfg: TALAConfig, layer_index: int) -> None:
        super().__init__()
        if cfg.architecture != "tala_swa":
            raise ValueError("TALASWAReferenceAttention requires architecture='tala_swa'")
        self.cfg = cfg
        self.layer_index = layer_index
        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_heads * (cfg.head_dim + cfg.position_dim),
            bias=False,
        )
        self.position_k = nn.Linear(cfg.hidden_size, cfg.position_dim, bias=False)
        self.base_bank = (
            JointLatentBank(
                cfg.hidden_size,
                cfg.base_width,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                decoder_only=layer_index != 0,
            )
            if cfg.base_width else None
        )
        self.stage_shared = JointLatentBank(
            cfg.hidden_size,
            cfg.stage_width,
            cfg.num_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )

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

    def _position(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        return apply_rope(
            self.position_k(hidden).unsqueeze(1),
            cos.to(hidden.dtype),
            sin.to(hidden.dtype),
        )

    @staticmethod
    def _add(base: Tensor | None, stage: Tensor) -> Tensor:
        return stage if base is None else base + stage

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
        query = self._query(hidden, cos, sin)
        if recursion == 1:
            if self.base_bank is None:
                base = None
            elif self.layer_index == 0:
                base = self.base_bank.write(hidden)
                memory["base"] = base
            elif external_base is None:
                raise RuntimeError("layer-specific Base decoder lacks global pre-L1 Base")
            else:
                base = external_base
                memory["base"] = base
            if base is None:
                base_k = base_v = None
            else:
                base_k, base_v = self.base_bank.decode(base)
                memory["_base_k"], memory["_base_v"] = base_k, base_v
            stage = self.stage_shared.write(hidden)
            memory["stage1"] = stage
            stage_k, stage_v = self.stage_shared.decode(stage)
            global_k = self._add(base_k, stage_k)
            global_v = self._add(base_v, stage_v)
            memory["_global_k"], memory["_global_v"] = global_k, global_v
            global_position = self._position(hidden, cos, sin)
            memory["kr1"] = global_position
            positional = global_position.expand(-1, self.cfg.num_heads, -1, -1)
            key = torch.cat((global_k, positional), dim=-1)
            # R1 uses the same single-source causal attention as TALA.
            length = segment_ids.shape[1]
            positions = torch.arange(length, device=segment_ids.device)
            legal = positions[None, :] <= positions[:, None]
            legal = legal[None, None] & (
                segment_ids[:, :, None] == segment_ids[:, None, :]
            )[:, None]
            heads = attention(
                query,
                key,
                global_v,
                legal,
                scale_dim=self.cfg.head_dim + self.cfg.position_dim,
                backend=self.cfg.backend,
                segment_ids=segment_ids,
            )
        else:
            if self.cfg.base_width:
                try:
                    base_k, base_v = memory["_base_k"], memory["_base_v"]
                except KeyError as error:
                    raise RuntimeError("Base Up result was not reused from R1") from error
            else:
                base_k = base_v = None
            global_k, global_v = memory["_global_k"], memory["_global_v"]
            global_position = memory["kr1"].expand(
                -1, self.cfg.num_heads, -1, -1
            )
            stage = self.stage_shared.write(hidden)
            stage_k, stage_v = self.stage_shared.decode(stage)
            local_k = self._add(base_k, stage_k)
            local_v = self._add(base_v, stage_v)
            local_position = self._position(hidden, cos, sin).expand(
                -1, self.cfg.num_heads, -1, -1
            )
            heads = _joint_source_attention(
                query,
                torch.cat((global_k, global_position), dim=-1),
                global_v,
                torch.cat((local_k, local_position), dim=-1),
                local_v,
                segment_ids,
                window=self.cfg.local_window or 64,
                scale_dim=self.cfg.head_dim + self.cfg.position_dim,
                backend=self.cfg.backend,
            )
        if trace is not None:
            trace.append({
                "family": "TALA_HYBRID_LOCAL64",
                "layer": self.layer_index + 1,
                "recursion": recursion,
                "base_down_owner": self.layer_index == 0 and self.cfg.base_width > 0,
                "base_up_reused_from_r1": recursion > 1 and self.cfg.base_width > 0,
                "source_slots_per_history_position": 1 if recursion == 1 else 2,
                "softmaxes": 1,
                "local_window": None if recursion == 1 else self.cfg.local_window,
            })
        batch, _, length, _ = heads.shape
        return heads.transpose(1, 2).reshape(batch, length, -1), memory
