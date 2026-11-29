"""Looped decoder implementations for the paper baselines."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..baseline_config import BaselineConfig
from .attention.baselines import BaselineReferenceAttention
from .components import RMSNorm, RotaryEmbedding, SwiGLU


_UNTIED_CODEC_NAME = re.compile(
    r"^(layers\.\d+\.attention)\.codecs\.\d+\.(down|up_k|up_v)\.weight$"
)
_UNTIED_NORM_NAME = re.compile(
    r"^(layers\.\d+\.attention)\.content_norm$"
)


def _canonical_initialization_name(name: str, cfg: BaselineConfig) -> str:
    """Preserve the tied LT-MLA initialization for its untied ablation."""
    if cfg.architecture != "lt_mla" or cfg.tied_memory:
        return name
    match = _UNTIED_CODEC_NAME.match(name)
    if match:
        return f"{match.group(1)}.banks.shared.{match.group(2)}.weight"
    match = _UNTIED_NORM_NAME.match(name)
    if match:
        return f"{match.group(1)}.banks.shared.norm.weight"
    return name


class BaselineDecoderBlock(nn.Module):
    def __init__(self, cfg: BaselineConfig, index: int) -> None:
        super().__init__()
        self.attn_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attention = BaselineReferenceAttention(cfg, index)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.ffn_hidden_size)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        segment_ids: Tensor,
        recursion: int,
        memory: dict[str, Any] | None,
        *,
        trace: list[dict[str, Any]] | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        attended, memory = self.attention(
            self.attn_in_norm(hidden), cos, sin, segment_ids,
            recursion, memory, trace=trace,
        )
        hidden = hidden + self.o_proj(attended)
        return hidden + self.mlp(self.mlp_in_norm(hidden)), memory


class BaselineLoopedTransformer(nn.Module):
    """Shared physical stack with architecture-specific memory lifetime."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            BaselineDecoderBlock(cfg, index) for index in range(cfg.num_layers)
        )
        self.update_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.output_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.position_dim, cfg.context_length)
        self._initialize()

    def _initialize(self) -> None:
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.is_meta:
                    continue
                canonical_name = _canonical_initialization_name(name, self.config)
                if (
                    canonical_name.endswith(".weight") and "norm" in canonical_name
                ) or canonical_name.endswith(".norm.weight"):
                    parameter.fill_(1)
                    continue
                key = int(hashlib.sha256(
                    f"{self.config.initialization_seed}:{canonical_name}".encode()
                ).hexdigest()[:16], 16)
                generator = torch.Generator(device=parameter.device).manual_seed(key)
                parameter.normal_(0, self.config.initializer_std, generator=generator)

    def forward(
        self,
        input_ids: Tensor,
        segment_ids: Tensor,
        position_ids: Tensor,
        *,
        labels: Tensor | None = None,
        trace: list[dict[str, Any]] | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        hidden = self.embedding(input_ids)
        cos, sin = self.rotary(position_ids, hidden.dtype)
        memories: list[dict[str, Any] | None] = [None] * len(self.layers)
        for recursion in range(1, self.config.recursions + 1):
            recursion_input = hidden
            for index, layer in enumerate(self.layers):
                hidden, memories[index] = layer(
                    hidden, cos, sin, segment_ids, recursion, memories[index],
                    trace=trace,
                )
            if recursion < self.config.recursions:
                hidden = recursion_input + self.update_norm(hidden - recursion_input)
        logits = F.linear(self.output_norm(hidden), self.embedding.weight)
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
            return (loss, hidden) if return_hidden else loss
        return (logits, hidden) if return_hidden else logits

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_baseline_model(
    raw: BaselineConfig | dict[str, Any],
) -> BaselineLoopedTransformer:
    cfg = raw if isinstance(raw, BaselineConfig) else BaselineConfig.from_dict(raw)
    return BaselineLoopedTransformer(cfg)
