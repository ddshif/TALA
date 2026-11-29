"""Verified R=1 cross-layer and grouped-query baselines.

The module preserves the frozen training-time forward semantics for the five
strong baselines used in the paper.  It intentionally exposes a simple full
forward path; it does not claim an optimized incremental cache implementation.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..components import (
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rope,
    attention,
    causal_document_mask,
    split_heads,
)
from .nonloop import DenseContentBank


VERIFIED_STRONG_KV_MODES = {
    "clla_share2",
    "cla2_mha",
    "yoco_swa",
    "gqa",
}


@dataclass(frozen=True)
class StrongKVConfig:
    architecture_id: str
    mode: str
    vocab_size: int = 50_257
    num_layers: int = 18
    hidden_size: int = 1_152
    num_heads: int = 18
    head_dim: int = 64
    position_dim: int = 32
    ffn_hidden_size: int = 4_608
    context_length: int = 4_096
    rank: int | None = None
    kv_heads: int | None = None
    self_layers: int | None = None
    cross_layers: int | None = None
    local_window: int | None = None
    rms_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    dropout: float = 0.0
    initialization_seed: int = 20_261_027
    backend: str = "reference"

    def __post_init__(self) -> None:
        if self.mode not in VERIFIED_STRONG_KV_MODES:
            raise ValueError(f"unsupported verified strong-KV mode: {self.mode}")
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("hidden/head mismatch")
        if self.dropout != 0:
            raise ValueError("paper models use dropout=0")
        if self.backend not in ("reference", "sdpa", "flex"):
            raise ValueError(f"unsupported attention backend: {self.backend}")
        if self.mode == "clla_share2":
            if not self.rank:
                raise ValueError("clla_share2 requires rank")
        elif self.mode == "gqa":
            if not self.kv_heads or self.num_heads % self.kv_heads:
                raise ValueError("gqa requires a positive KV-head divisor")
        elif self.mode == "yoco_swa":
            if (
                not self.self_layers
                or not self.cross_layers
                or self.self_layers + self.cross_layers != self.num_layers
                or not self.local_window
            ):
                raise ValueError("yoco_swa requires self/cross layer counts and window")

    @property
    def native_full_rope(self) -> bool:
        return self.mode == "yoco_swa"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _local_legal(segment_ids: Tensor, window: int) -> Tensor:
    legal = causal_document_mask(segment_ids)
    length = segment_ids.shape[1]
    positions = torch.arange(length, device=segment_ids.device)
    within_window = positions[None, :] >= positions[:, None] - (window - 1)
    return legal & within_window[None, None]


class ProjectQueryPosition(nn.Module):
    def __init__(self, cfg: StrongKVConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_heads * (cfg.head_dim + cfg.position_dim),
            bias=False,
        )
        self.position_k = nn.Linear(cfg.hidden_size, cfg.position_dim, bias=False)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, length, self.cfg.num_heads, -1).transpose(1, 2)
        content, position = query.split((self.cfg.head_dim, self.cfg.position_dim), dim=-1)
        position = apply_rope(position, cos.to(query.dtype), sin.to(query.dtype))
        raw_key = self.position_k(hidden).unsqueeze(1)
        position_key = apply_rope(raw_key, cos.to(raw_key.dtype), sin.to(raw_key.dtype))
        return torch.cat((content, position), dim=-1), position_key


class LatentDecoder(nn.Module):
    def __init__(self, cfg: StrongKVConfig, rank: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.rank = rank
        self.up_k = nn.Linear(rank, cfg.hidden_size, bias=False)
        self.up_v = nn.Linear(rank, cfg.hidden_size, bias=False)

    def forward(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        return (
            split_heads(self.up_k(latent), self.cfg.num_heads, self.cfg.head_dim),
            split_heads(self.up_v(latent), self.cfg.num_heads, self.cfg.head_dim),
        )


class CLLAAttention(nn.Module):
    def __init__(self, cfg: StrongKVConfig, layer: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer = layer
        self.qpos = ProjectQueryPosition(cfg)
        self.writer = (
            nn.Linear(cfg.hidden_size, int(cfg.rank or 0), bias=False)
            if layer % 2 == 0 else None
        )
        self.writer_norm = (
            RMSNorm(int(cfg.rank or 0), cfg.rms_norm_eps)
            if layer % 2 == 0 else None
        )
        self.decoder = LatentDecoder(cfg, int(cfg.rank or 0))

    def write(self, hidden: Tensor) -> Tensor:
        if self.writer is None or self.writer_norm is None:
            raise RuntimeError("only the first layer of a CLLA pair may write")
        return self.writer_norm(self.writer(hidden))

    def attend(
        self,
        hidden: Tensor,
        latent: Tensor,
        cos: Tensor,
        sin: Tensor,
        legal: Tensor,
        segment_ids: Tensor,
    ) -> Tensor:
        query, position = self.qpos(hidden, cos, sin)
        key, value = self.decoder(latent)
        key = torch.cat((key, position.expand(-1, self.cfg.num_heads, -1, -1)), dim=-1)
        output = attention(
            query, key, value, legal,
            scale_dim=self.cfg.head_dim + self.cfg.position_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
        )
        return output.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)


class CLAAttention(nn.Module):
    def __init__(self, cfg: StrongKVConfig, layer: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer = layer
        self.qpos = ProjectQueryPosition(cfg)
        self.writer = DenseContentBank(cfg) if layer % 2 == 0 else None

    def write(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        if self.writer is None:
            raise RuntimeError("CLA consumer has no content K/V writer")
        return self.writer.write_decode(hidden, self.cfg)

    def attend(
        self,
        hidden: Tensor,
        key_value: tuple[Tensor, Tensor],
        cos: Tensor,
        sin: Tensor,
        legal: Tensor,
        segment_ids: Tensor,
    ) -> Tensor:
        query, position = self.qpos(hidden, cos, sin)
        key, value = key_value
        key = torch.cat((key, position.expand(-1, self.cfg.num_heads, -1, -1)), dim=-1)
        output = attention(
            query, key, value, legal,
            scale_dim=self.cfg.head_dim + self.cfg.position_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
        )
        return output.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)


class GQAAttention(nn.Module):
    def __init__(self, cfg: StrongKVConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.qpos = ProjectQueryPosition(cfg)
        width = int(cfg.kv_heads or 0) * cfg.head_dim
        self.k_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, width, bias=False)

    def write(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        return (
            split_heads(self.k_proj(hidden), int(self.cfg.kv_heads or 0), self.cfg.head_dim),
            split_heads(self.v_proj(hidden), int(self.cfg.kv_heads or 0), self.cfg.head_dim),
        )

    def attend(
        self,
        hidden: Tensor,
        key_value: tuple[Tensor, Tensor],
        cos: Tensor,
        sin: Tensor,
        legal: Tensor,
        segment_ids: Tensor,
    ) -> Tensor:
        query, position = self.qpos(hidden, cos, sin)
        key, value = key_value
        repeat = self.cfg.num_heads // int(self.cfg.kv_heads or 0)
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)
        key = torch.cat((key, position.expand(-1, self.cfg.num_heads, -1, -1)), dim=-1)
        output = attention(
            query, key, value, legal,
            scale_dim=self.cfg.head_dim + self.cfg.position_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
        )
        return output.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)


class YOCOAttention(nn.Module):
    def __init__(self, cfg: StrongKVConfig, *, writer: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.writer_enabled = writer
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False) if writer else None
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False) if writer else None

    def query(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        raw = split_heads(self.q_proj(hidden), self.cfg.num_heads, self.cfg.head_dim)
        return apply_rope(raw, cos.to(raw.dtype), sin.to(raw.dtype))

    def write(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        if self.k_proj is None or self.v_proj is None:
            raise RuntimeError("YOCO cross reader has no K/V writer")
        raw_key = split_heads(self.k_proj(hidden), self.cfg.num_heads, self.cfg.head_dim)
        return (
            apply_rope(raw_key, cos.to(raw_key.dtype), sin.to(raw_key.dtype)),
            split_heads(self.v_proj(hidden), self.cfg.num_heads, self.cfg.head_dim),
        )

    def attend(
        self,
        hidden: Tensor,
        key_value: tuple[Tensor, Tensor],
        cos: Tensor,
        sin: Tensor,
        legal: Tensor,
        segment_ids: Tensor,
        window: int | None = None,
    ) -> Tensor:
        query = self.query(hidden, cos, sin)
        output = attention(
            query, key_value[0], key_value[1], legal,
            scale_dim=self.cfg.head_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
            window=window,
        )
        return output.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)


class StrongKVBlock(nn.Module):
    def __init__(self, cfg: StrongKVConfig, index: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.index = index
        self.attn_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.mode == "clla_share2":
            self.attention = CLLAAttention(cfg, index)
        elif cfg.mode == "cla2_mha":
            self.attention = CLAAttention(cfg, index)
        elif cfg.mode == "gqa":
            self.attention = GQAAttention(cfg)
        elif cfg.mode == "yoco_swa":
            self.attention = YOCOAttention(cfg, writer=index < int(cfg.self_layers or 0))
        else:
            raise AssertionError(cfg.mode)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.ffn_hidden_size)

    def finish(self, hidden: Tensor, attended: Tensor) -> Tensor:
        hidden = hidden + self.o_proj(attended)
        return hidden + self.mlp(self.mlp_in_norm(hidden))


class StrongKVTransformer(nn.Module):
    def __init__(self, cfg: StrongKVConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(StrongKVBlock(cfg, index) for index in range(cfg.num_layers))
        self.output_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        rotary_width = cfg.head_dim if cfg.native_full_rope else cfg.position_dim
        self.rotary = RotaryEmbedding(rotary_width, cfg.context_length)
        self.yoco_global_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps) if cfg.mode == "yoco_swa" else None
        self.yoco_global_k = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False) if cfg.mode == "yoco_swa" else None
        self.yoco_global_v = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False) if cfg.mode == "yoco_swa" else None
        self._initialize()

    def _initialize(self) -> None:
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.is_meta:
                    continue
                if name.endswith(".weight") and "norm" in name:
                    parameter.fill_(1)
                    continue
                key = int(hashlib.sha256(
                    f"{self.config.initialization_seed}:{name}".encode()
                ).hexdigest()[:16], 16)
                generator = torch.Generator(device=parameter.device).manual_seed(key)
                parameter.normal_(0, self.config.initializer_std, generator=generator)

    def _global_yoco_kv(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        if self.yoco_global_norm is None or self.yoco_global_k is None or self.yoco_global_v is None:
            raise RuntimeError("YOCO global writer is missing")
        source = self.yoco_global_norm(hidden)
        raw_key = split_heads(self.yoco_global_k(source), self.config.num_heads, self.config.head_dim)
        return (
            apply_rope(raw_key, cos.to(raw_key.dtype), sin.to(raw_key.dtype)),
            split_heads(self.yoco_global_v(source), self.config.num_heads, self.config.head_dim),
        )

    def forward(
        self,
        input_ids: Tensor,
        segment_ids: Tensor,
        position_ids: Tensor,
        *,
        labels: Tensor | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> Tensor:
        hidden = self.embedding(input_ids)
        cos, sin = self.rotary(position_ids, hidden.dtype)
        full_legal = causal_document_mask(segment_ids)
        local_legal = (
            _local_legal(segment_ids, int(self.config.local_window or 0))
            if self.config.mode == "yoco_swa" else None
        )
        pair_state: Tensor | tuple[Tensor, Tensor] | None = None
        yoco_global: tuple[Tensor, Tensor] | None = None

        for index, block in enumerate(self.layers):
            normalized = block.attn_in_norm(hidden)
            if self.config.mode == "clla_share2":
                module: CLLAAttention = block.attention  # type: ignore[assignment]
                if index % 2 == 0:
                    pair_state = module.write(normalized)
                if not isinstance(pair_state, Tensor):
                    raise RuntimeError("CLLA pair latent is missing")
                attended = module.attend(normalized, pair_state, cos, sin, full_legal, segment_ids)
                detail = "pair_writer" if index % 2 == 0 else "pair_consumer"
            elif self.config.mode == "cla2_mha":
                module: CLAAttention = block.attention  # type: ignore[assignment]
                if index % 2 == 0:
                    pair_state = module.write(normalized)
                if not isinstance(pair_state, tuple):
                    raise RuntimeError("CLA pair K/V is missing")
                attended = module.attend(normalized, pair_state, cos, sin, full_legal, segment_ids)
                detail = "content_kv_writer" if index % 2 == 0 else "content_kv_consumer"
            elif self.config.mode == "gqa":
                module: GQAAttention = block.attention  # type: ignore[assignment]
                attended = module.attend(
                    normalized, module.write(normalized), cos, sin, full_legal, segment_ids
                )
                detail = f"kv_heads={self.config.kv_heads}"
            else:
                module: YOCOAttention = block.attention  # type: ignore[assignment]
                if index < int(self.config.self_layers or 0):
                    if local_legal is None:
                        raise RuntimeError("YOCO local legality is missing")
                    attended = module.attend(
                        normalized, module.write(normalized, cos, sin), cos, sin,
                        local_legal, segment_ids, int(self.config.local_window or 0),
                    )
                    detail = f"self_decoder_swa{self.config.local_window}"
                else:
                    if yoco_global is None:
                        raise RuntimeError("YOCO global cache is missing")
                    attended = module.attend(
                        normalized, yoco_global, cos, sin, full_legal, segment_ids
                    )
                    detail = "cross_decoder_shared_global_kv"

            hidden = block.finish(hidden, attended)
            if self.config.mode == "yoco_swa" and index == int(self.config.self_layers or 0) - 1:
                yoco_global = self._global_yoco_kv(hidden, cos, sin)
            if trace is not None:
                trace.append({
                    "layer": index + 1,
                    "recursion": 1,
                    "mode": self.config.mode,
                    "detail": detail,
                    "single_softmax": True,
                    "position": "native_full_rope" if self.config.native_full_rope else "private_Pos32",
                })

        logits = F.linear(self.output_norm(hidden), self.embedding.weight)
        if labels is None:
            return logits
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_strong_kv_model(
    raw: StrongKVConfig | dict[str, Any],
) -> StrongKVTransformer:
    config = raw if isinstance(raw, StrongKVConfig) else StrongKVConfig(**raw)
    return StrongKVTransformer(config)
