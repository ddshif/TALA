"""Looped decoder using the validated TALA recurrence and objective."""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import TALAConfig
from .attention.tala import TALAReferenceAttention
from .attention.tala_swa import TALASWAReferenceAttention
from .components import RMSNorm, RotaryEmbedding, SwiGLU


class DecoderBlock(nn.Module):
    def __init__(self, cfg: TALAConfig, layer_index: int) -> None:
        super().__init__()
        self.attn_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.architecture == "tala":
            self.attention = TALAReferenceAttention(cfg, layer_index)
        else:
            self.attention = TALASWAReferenceAttention(cfg, layer_index)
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
        **kwargs: Any,
    ) -> tuple[Tensor, dict[str, Any]]:
        attended, memory = self.attention(
            self.attn_in_norm(hidden), cos, sin, segment_ids,
            recursion, memory, **kwargs,
        )
        hidden = hidden + self.o_proj(attended)
        return hidden + self.mlp(self.mlp_in_norm(hidden)), memory


class LoopedTransformer(nn.Module):
    """Shared-parameter physical stack executed ``recursions`` times."""

    def __init__(self, cfg: TALAConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            DecoderBlock(cfg, layer_index) for layer_index in range(cfg.num_layers)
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
                if name.endswith(".weight") and "norm" in name:
                    parameter.fill_(1)
                    continue
                is_stage = (
                    self.config.architecture == "tala"
                    and ".stage_shared." in name
                )
                seed = (
                    self.config.stage_initialization_seed
                    if is_stage else self.config.initialization_seed
                )
                key = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:16], 16)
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
        hidden = self.forward_embeddings(self.embedding(input_ids), segment_ids, position_ids, trace=trace)
        logits = F.linear(self.output_norm(hidden), self.embedding.weight)
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
            return (loss, hidden) if return_hidden else loss
        return (logits, hidden) if return_hidden else logits

    def forward_embeddings(self, hidden: Tensor, segment_ids: Tensor, position_ids: Tensor, *,
                           trace: list[dict[str, Any]] | None = None) -> Tensor:
        """Run the shared decoder stack on pre-context embeddings [B, T, D].

        Return the last hidden state before output normalization. Keep the same
        autograd graph for all Base readers. Each call owns fresh sequence state.
        """
        if (hidden.ndim != 3 or hidden.shape[-1] != self.config.hidden_size
                or segment_ids.shape not in (hidden.shape[:2], (1, hidden.shape[1]))
                or position_ids.shape not in (hidden.shape[:2], (1, hidden.shape[1]))):
            raise ValueError("expected embeddings [B,T,D] and matching segment and position IDs [B,T]")
        cos, sin = self.rotary(position_ids, hidden.dtype)
        memories: list[dict[str, Any] | None] = [None] * len(self.layers)
        for recursion in range(1, self.config.recursions + 1):
            recursion_input = hidden
            for index, layer in enumerate(self.layers):
                group_start = index - index % self.config.group_span
                if index == group_start:
                    external_base = None
                elif self.config.architecture == "tala_swa":
                    external_base = memories[0]["base"]
                else:
                    external_base = memories[group_start]["c1"]
                hidden, memories[index] = layer(
                    hidden, cos, sin, segment_ids, recursion, memories[index],
                    external_base=external_base, trace=trace,
                )
            if recursion < self.config.recursions:
                hidden = recursion_input + self.update_norm(hidden - recursion_input)
        return hidden

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_model(raw: TALAConfig | dict[str, Any]) -> LoopedTransformer:
    cfg = raw if isinstance(raw, TALAConfig) else TALAConfig.from_dict(raw)
    return LoopedTransformer(cfg)
