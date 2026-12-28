"""Native R=1 reference implementations for verified non-loop paths.

Modes are added only after an old-vs-release oracle passes; an unknown mode
fails closed instead of silently becoming dense MHA.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...models.components import (
    JointLatentBank,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rope,
    attention,
    causal_document_mask,
    split_heads,
)


VERIFIED_MODES = {
    "gall_mla",
    "mla",
    "direct_token_mha",
    "dense_mha",
    "memory_attn_core",
    "table_kv_mha",
    "table_v_mha",
    "table_k_mha",
    "shared_table_mla",
    "direct_embedding_mla",
    "mha_factorized_base",
    "gall_mla_no_l1_stage",
    "mla_by_layer",
    "split_base_mla",
    "local_base_mla",
}


@dataclass(frozen=True)
class NonLoopConfig:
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
    base_rank: int | None = None
    stage_rank: int | None = None
    mla_rank: int | None = None
    rms_norm_eps: float = 1e-6
    memory_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    dropout: float = 0.0
    initialization_seed: int = 20_261_027
    initial_table_path: str | None = None
    initial_projection_path: str | None = None
    stage_start_layer: int = 1
    layer_ranks: tuple[int, ...] | None = None
    base_k_rank: int | None = None
    base_v_rank: int | None = None
    local_kind: str | None = None
    hash_rows: int | None = None
    hash_rank: int | None = None
    backend: str = "reference"

    def __post_init__(self) -> None:
        if self.mode not in VERIFIED_MODES:
            raise ValueError(f"unsupported verified non-loop mode: {self.mode}")
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("hidden/head mismatch")
        if self.dropout != 0:
            raise ValueError("paper models use dropout=0")
        if self.backend not in ("reference", "sdpa", "flex"):
            raise ValueError(f"unsupported attention backend: {self.backend}")
        if self.mode in {"gall_mla", "shared_table_mla", "gall_mla_no_l1_stage"}:
            if not self.base_rank or not self.stage_rank or self.mla_rank is not None:
                raise ValueError(f"{self.mode} requires Base and Stage ranks")
            expected_start = 2 if self.mode == "gall_mla_no_l1_stage" else 1
            if self.stage_start_layer != expected_start:
                raise ValueError(f"{self.mode} requires stage_start_layer={expected_start}")
        elif self.mode == "direct_embedding_mla":
            if not self.stage_rank or self.base_rank is not None or self.mla_rank is not None:
                raise ValueError("direct_embedding_mla requires Stage rank only")
        elif self.mode == "mha_factorized_base":
            if not self.base_rank or self.stage_rank is not None or self.mla_rank is not None:
                raise ValueError("mha_factorized_base requires Base rank only")
        elif self.mode == "mla":
            if not self.mla_rank or self.base_rank is not None or self.stage_rank is not None:
                raise ValueError("mla requires mla_rank only")
        elif self.mode == "mla_by_layer":
            if (
                self.layer_ranks is None
                or len(self.layer_ranks) != self.num_layers
                or any(rank <= 0 for rank in self.layer_ranks)
            ):
                raise ValueError("mla_by_layer requires one positive rank per layer")
            if any(value is not None for value in (
                self.base_rank, self.stage_rank, self.mla_rank,
                self.base_k_rank, self.base_v_rank,
            )):
                raise ValueError("mla_by_layer uses layer_ranks only")
        elif self.mode == "split_base_mla":
            if not self.base_k_rank or not self.base_v_rank or not self.stage_rank:
                raise ValueError("split_base_mla requires Base-K, Base-V, and Stage ranks")
            if any(value is not None for value in (self.base_rank, self.mla_rank, self.layer_ranks)):
                raise ValueError("split_base_mla received an incompatible latent rank")
        elif self.mode == "local_base_mla":
            if not self.base_rank or not self.stage_rank:
                raise ValueError("local_base_mla requires Base and Stage ranks")
            if self.local_kind not in {
                "bigram_linear", "depthwise_conv4", "context_gate", "hashed_bigram",
            }:
                raise ValueError("local_base_mla requires a verified causal local_kind")
            if self.local_kind == "hashed_bigram" and (not self.hash_rows or not self.hash_rank):
                raise ValueError("hashed_bigram requires hash_rows and hash_rank")
            if any(value is not None for value in (
                self.mla_rank, self.layer_ranks, self.base_k_rank, self.base_v_rank,
            )):
                raise ValueError("local_base_mla received an incompatible latent rank")
        elif any(value is not None for value in (self.base_rank, self.stage_rank, self.mla_rank)):
            raise ValueError(f"{self.mode} does not use a latent rank")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LatentWriter(nn.Module):
    def __init__(self, cfg: NonLoopConfig, rank: int) -> None:
        super().__init__()
        self.rank = rank
        self.down = nn.Linear(cfg.hidden_size, rank, bias=False)
        self.norm = RMSNorm(rank, cfg.rms_norm_eps)

    def write(self, hidden: Tensor) -> Tensor:
        return self.norm(self.down(hidden))


class DenseContentBank(nn.Module):
    def __init__(self, cfg: NonLoopConfig) -> None:
        super().__init__()
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def write_decode(self, hidden: Tensor, cfg: NonLoopConfig) -> tuple[Tensor, Tensor]:
        return (
            split_heads(self.k_proj(hidden), cfg.num_heads, cfg.head_dim),
            split_heads(self.v_proj(hidden), cfg.num_heads, cfg.head_dim),
        )


class HeadwiseRMSNorm(nn.Module):
    def __init__(self, heads: int, width: int, eps: float) -> None:
        super().__init__()
        self.heads = heads
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        dtype = hidden.dtype
        value = hidden.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return value.to(dtype) * self.weight.to(dtype)


class TokenTable(nn.Module):
    def __init__(self, cfg: NonLoopConfig) -> None:
        super().__init__()
        self.table = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.norm = HeadwiseRMSNorm(
            cfg.num_heads, cfg.head_dim, cfg.memory_norm_eps
        )
        self.cfg = cfg

    def forward(self, token_ids: Tensor) -> Tensor:
        batch, length = token_ids.shape
        value = self.table(token_ids).view(
            batch, length, self.cfg.num_heads, self.cfg.head_dim
        )
        return self.norm(value).transpose(1, 2)


class SharedBaseTable(nn.Module):
    """One token-indexed Base table shared by every physical-layer reader."""

    def __init__(self, cfg: NonLoopConfig, rank: int) -> None:
        super().__init__()
        self.table = nn.Embedding(cfg.vocab_size, rank)
        self.norm = RMSNorm(rank, cfg.rms_norm_eps)

    def write(self, token_ids: Tensor) -> Tensor:
        return self.norm(self.table(token_ids))


class SplitBaseDecoder(nn.Module):
    """Layer-private K/V decoders for independently stored Base banks."""

    def __init__(self, cfg: NonLoopConfig, k_rank: int, v_rank: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.k_rank = k_rank
        self.v_rank = v_rank
        self.up_k = nn.Linear(k_rank, cfg.hidden_size, bias=False)
        self.up_v = nn.Linear(v_rank, cfg.hidden_size, bias=False)

    def decode(self, base: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        if set(base) != {"k", "v"}:
            raise RuntimeError("split Base requires exactly K and V latent banks")
        return (
            split_heads(self.up_k(base["k"]), self.cfg.num_heads, self.cfg.head_dim),
            split_heads(self.up_v(base["v"]), self.cfg.num_heads, self.cfg.head_dim),
        )

class LocalBaseWriter(nn.Module):
    """Causal contextual Base writers; the added branch is zero at initialization."""

    DOC_START_SENTINEL = 65_535
    HASH_A = 0x9E3779B1
    HASH_B = 0x85EBCA77
    HASH_C = 0xC2B2AE3D

    def __init__(self, cfg: NonLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.kind = str(cfg.local_kind)
        rank = int(cfg.base_rank or 0)
        self.native = LatentWriter(cfg, rank)
        self.previous = (
            nn.Linear(cfg.hidden_size, rank, bias=False)
            if self.kind == "bigram_linear" else None
        )
        self.depthwise = (
            nn.Parameter(torch.zeros(3, cfg.hidden_size))
            if self.kind == "depthwise_conv4" else None
        )
        self.gate = (
            nn.Linear(cfg.hidden_size, rank, bias=False)
            if self.kind == "context_gate" else None
        )
        self.hash_table = (
            nn.Embedding(int(cfg.hash_rows or 0), int(cfg.hash_rank or 0))
            if self.kind == "hashed_bigram" else None
        )
        self.hash_up = (
            nn.Linear(int(cfg.hash_rank or 0), rank, bias=False)
            if self.kind == "hashed_bigram" else None
        )

    @staticmethod
    def _previous(hidden: Tensor, segment_ids: Tensor, offset: int) -> tuple[Tensor, Tensor]:
        output = torch.zeros_like(hidden)
        valid = torch.zeros_like(segment_ids, dtype=torch.bool)
        if hidden.shape[1] > offset:
            same = segment_ids[:, offset:] == segment_ids[:, :-offset]
            output[:, offset:] = hidden[:, :-offset] * same.unsqueeze(-1).to(hidden.dtype)
            valid[:, offset:] = same
        return output, valid

    @classmethod
    def stable_hash(cls, previous_ids: Tensor, current_ids: Tensor) -> Tensor:
        value = previous_ids.to(torch.int64) * cls.HASH_A
        value = torch.bitwise_xor(value, current_ids.to(torch.int64) * cls.HASH_B)
        value = torch.bitwise_xor(value, torch.full_like(value, cls.HASH_C))
        return torch.bitwise_and(value, 0xFFFF)

    def write(self, embedding: Tensor, token_ids: Tensor, segment_ids: Tensor) -> Tensor:
        raw = self.native.down(embedding)
        if self.kind == "bigram_linear":
            previous, _ = self._previous(embedding, segment_ids, 1)
            assert self.previous is not None
            raw = raw + self.previous(previous)
        elif self.kind == "depthwise_conv4":
            assert self.depthwise is not None
            mixed = embedding
            for offset in range(1, 4):
                previous, _ = self._previous(embedding, segment_ids, offset)
                mixed = mixed + previous * self.depthwise[offset - 1].to(embedding.dtype)
            raw = self.native.down(mixed)
        elif self.kind == "context_gate":
            assert self.gate is not None
            total = torch.zeros_like(embedding)
            count = torch.zeros((*embedding.shape[:2], 1), dtype=embedding.dtype, device=embedding.device)
            for offset in range(1, 4):
                previous, valid = self._previous(embedding, segment_ids, offset)
                total = total + previous
                count = count + valid.unsqueeze(-1).to(embedding.dtype)
            context = total / count.clamp_min(1)
            raw = raw * (1 + torch.tanh(self.gate(context)))
        elif self.kind == "hashed_bigram":
            assert self.hash_table is not None and self.hash_up is not None
            previous_ids = torch.full_like(token_ids, self.DOC_START_SENTINEL)
            if token_ids.shape[1] > 1:
                same = segment_ids[:, 1:] == segment_ids[:, :-1]
                previous_ids[:, 1:] = torch.where(
                    same, token_ids[:, :-1], previous_ids[:, 1:]
                )
            index = self.stable_hash(previous_ids, token_ids)
            if self.hash_table.num_embeddings != 65_536:
                index = torch.remainder(index, self.hash_table.num_embeddings)
            raw = raw + self.hash_up(self.hash_table(index))
        else:
            raise AssertionError(self.kind)
        return self.native.norm(raw)

    def zero_added_branch(self) -> None:
        with torch.no_grad():
            if self.previous is not None:
                self.previous.weight.zero_()
            if self.depthwise is not None:
                self.depthwise.zero_()
            if self.gate is not None:
                self.gate.weight.zero_()
            if self.hash_up is not None:
                self.hash_up.weight.zero_()


class NonLoopAttention(nn.Module):
    def __init__(self, cfg: NonLoopConfig, layer_index: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_index = layer_index
        self.mode = cfg.mode
        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.hidden_size + cfg.num_heads * cfg.position_dim,
            bias=False,
        )
        self.position_k = nn.Linear(cfg.hidden_size, cfg.position_dim, bias=False)
        self.stage: JointLatentBank | None = None
        self.base_decoder: JointLatentBank | None = None
        self.split_base_decoder: SplitBaseDecoder | None = None
        self.mla: JointLatentBank | None = None
        self.contextual: DenseContentBank | None = None
        self.contextual_k: nn.Linear | None = None
        self.token_k: nn.Linear | None = None
        self.token_v: nn.Linear | None = None
        self.k_table: TokenTable | None = None
        self.v_table: TokenTable | None = None

        if self.mode in {
            "gall_mla", "shared_table_mla", "gall_mla_no_l1_stage", "local_base_mla",
        }:
            self.base_decoder = JointLatentBank(
                cfg.hidden_size, int(cfg.base_rank or 0), cfg.num_heads,
                cfg.head_dim, cfg.rms_norm_eps, decoder_only=True,
            )
            if layer_index + 1 >= cfg.stage_start_layer:
                self.stage = JointLatentBank(
                    cfg.hidden_size, int(cfg.stage_rank or 0), cfg.num_heads,
                    cfg.head_dim, cfg.rms_norm_eps,
                )
        elif self.mode == "split_base_mla":
            self.split_base_decoder = SplitBaseDecoder(
                cfg, int(cfg.base_k_rank or 0), int(cfg.base_v_rank or 0)
            )
            self.stage = JointLatentBank(
                cfg.hidden_size, int(cfg.stage_rank or 0), cfg.num_heads,
                cfg.head_dim, cfg.rms_norm_eps,
            )
        elif self.mode in {"mla", "mla_by_layer"}:
            rank = (
                int(cfg.mla_rank or 0) if self.mode == "mla"
                else int((cfg.layer_ranks or ())[layer_index])
            )
            self.mla = JointLatentBank(
                cfg.hidden_size, rank, cfg.num_heads,
                cfg.head_dim, cfg.rms_norm_eps,
            )
        elif self.mode == "direct_embedding_mla":
            self.stage = JointLatentBank(
                cfg.hidden_size, int(cfg.stage_rank or 0), cfg.num_heads,
                cfg.head_dim, cfg.rms_norm_eps,
            )
            self.token_k = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.token_v = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        elif self.mode == "mha_factorized_base":
            self.contextual = DenseContentBank(cfg)
            self.base_decoder = JointLatentBank(
                cfg.hidden_size, int(cfg.base_rank or 0), cfg.num_heads,
                cfg.head_dim, cfg.rms_norm_eps, decoder_only=True,
            )
        elif self.mode in {
            "dense_mha", "direct_token_mha", "table_kv_mha",
            "table_v_mha", "table_k_mha",
        }:
            self.contextual = DenseContentBank(cfg)
            if self.mode == "direct_token_mha":
                self.token_k = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
                self.token_v = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            if self.mode in {"table_kv_mha", "table_k_mha"}:
                self.k_table = TokenTable(cfg)
            if self.mode in {"table_kv_mha", "table_v_mha"}:
                self.v_table = TokenTable(cfg)
        elif self.mode == "memory_attn_core":
            self.contextual_k = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.v_table = TokenTable(cfg)

    def project_query_position(self, hidden, cos, sin):
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch, length, self.cfg.num_heads, -1
        ).transpose(1, 2)
        content_query, position_query = query.split(
            (self.cfg.head_dim, self.cfg.position_dim), dim=-1
        )
        position_query = apply_rope(
            position_query, cos.to(query.dtype), sin.to(query.dtype)
        )
        position_key = apply_rope(
            self.position_k(hidden).unsqueeze(1),
            cos.to(hidden.dtype), sin.to(hidden.dtype),
        )
        return torch.cat((content_query, position_query), dim=-1), position_key

    def content(self, hidden, token_embedding, token_ids, base):
        sources: list[str]

        if self.mode in {
            "gall_mla", "shared_table_mla", "gall_mla_no_l1_stage", "local_base_mla",
        }:
            if base is None or self.base_decoder is None:
                raise RuntimeError("gall_mla requires one embedding-written Base")
            key, value = self.base_decoder.decode(base)
            if self.stage is not None:
                stage = self.stage.write(hidden)
                stage_key, stage_value = self.stage.decode(stage)
                key, value = key + stage_key, value + stage_value
            sources = [
                "global_token_table_base" if self.mode == "shared_table_mla"
                else "global_embedding_base",
            ]
            if self.stage is not None:
                sources.append("current_layer_stage")
        elif self.mode == "split_base_mla":
            if not isinstance(base, dict) or self.split_base_decoder is None or self.stage is None:
                raise RuntimeError("split_base_mla requires global K/V Base banks")
            key, value = self.split_base_decoder.decode(base)
            stage = self.stage.write(hidden)
            stage_key, stage_value = self.stage.decode(stage)
            key, value = key + stage_key, value + stage_value
            sources = ["global_base_k", "global_base_v", "current_layer_stage"]
        elif self.mode in {"mla", "mla_by_layer"}:
            assert self.mla is not None
            latent = self.mla.write(hidden)
            key, value = self.mla.decode(latent)
            sources = ["current_layer_mla"]
        elif self.mode == "direct_embedding_mla":
            assert self.stage is not None and self.token_k is not None and self.token_v is not None
            stage = self.stage.write(hidden)
            key, value = self.stage.decode(stage)
            key = key + split_heads(
                self.token_k(token_embedding), self.cfg.num_heads, self.cfg.head_dim
            )
            value = value + split_heads(
                self.token_v(token_embedding), self.cfg.num_heads, self.cfg.head_dim
            )
            sources = ["current_layer_stage", "layer_specific_direct_embedding_KV"]
        elif self.mode == "mha_factorized_base":
            if base is None or self.contextual is None or self.base_decoder is None:
                raise RuntimeError("mha_factorized_base requires dense K/V and shared Base")
            key, value = self.contextual.write_decode(hidden, self.cfg)
            base_key, base_value = self.base_decoder.decode(base)
            key, value = key + base_key, value + base_value
            sources = ["dense_contextual_KV", "shared_factorized_base"]
        elif self.mode == "memory_attn_core":
            assert self.contextual_k is not None and self.v_table is not None
            key = split_heads(
                self.contextual_k(hidden), self.cfg.num_heads, self.cfg.head_dim
            )
            value = key + self.v_table(token_ids)
            sources = ["contextual_K_pre_positional", "V_equals_K_plus_V_table"]
        else:
            assert self.contextual is not None
            key, value = self.contextual.write_decode(hidden, self.cfg)
            sources = ["dense_contextual_KV"]
            if self.token_k is not None:
                assert self.token_v is not None
                key = key + split_heads(
                    self.token_k(token_embedding), self.cfg.num_heads, self.cfg.head_dim
                )
                value = value + split_heads(
                    self.token_v(token_embedding), self.cfg.num_heads, self.cfg.head_dim
                )
                sources.append("layer_specific_direct_embedding_KV")
            if self.k_table is not None:
                key = key + self.k_table(token_ids)
                sources.append("layer_private_K_table")
            if self.v_table is not None:
                value = value + self.v_table(token_ids)
                sources.append("layer_private_V_table")

        return key, value, sources

    def forward(
        self,
        hidden: Tensor,
        token_embedding: Tensor,
        token_ids: Tensor,
        cos: Tensor,
        sin: Tensor,
        segment_ids: Tensor,
        *,
        base: Tensor | dict[str, Tensor] | None,
        trace: list[dict[str, Any]] | None,
    ) -> Tensor:
        batch, length, _ = hidden.shape
        full_query, position_key = self.project_query_position(hidden, cos, sin)
        key, value, sources = self.content(hidden, token_embedding, token_ids, base)
        full_key = torch.cat((
            key,
            position_key.expand(-1, self.cfg.num_heads, -1, -1),
        ), dim=-1)
        legal = causal_document_mask(segment_ids)
        heads = attention(
            full_query, full_key, value, legal,
            scale_dim=self.cfg.head_dim + self.cfg.position_dim,
            backend=self.cfg.backend,
            segment_ids=segment_ids,
        )
        if trace is not None:
            trace.append({
                "layer": self.layer_index + 1,
                "recursion": 1,
                "mode": self.mode,
                "content_sources": sources,
                "single_softmax": True,
                "position_bank": "Pos32_private_per_physical_layer",
                "has_wv": self.mode != "memory_attn_core",
            })
        return heads.transpose(1, 2).reshape(batch, length, -1)


class NonLoopBlock(nn.Module):
    def __init__(self, cfg: NonLoopConfig, index: int) -> None:
        super().__init__()
        self.attn_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attention = NonLoopAttention(cfg, index)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_in_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.ffn_hidden_size)

    def forward(
        self,
        hidden: Tensor,
        token_embedding: Tensor,
        token_ids: Tensor,
        cos: Tensor,
        sin: Tensor,
        segment_ids: Tensor,
        *,
        base: Tensor | dict[str, Tensor] | None,
        trace: list[dict[str, Any]] | None,
    ) -> Tensor:
        attended = self.attention(
            self.attn_in_norm(hidden), token_embedding, token_ids,
            cos, sin, segment_ids, base=base, trace=trace,
        )
        hidden = hidden + self.o_proj(attended)
        return hidden + self.mlp(self.mlp_in_norm(hidden))


class NonLoopTransformer(nn.Module):
    def __init__(self, cfg: NonLoopConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            NonLoopBlock(cfg, index) for index in range(cfg.num_layers)
        )
        self.output_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.position_dim, cfg.context_length)
        self.base_writer = (
            LatentWriter(cfg, int(cfg.base_rank or 0))
            if cfg.mode in {"gall_mla", "gall_mla_no_l1_stage", "mha_factorized_base"} else None
        )
        self.local_base_writer = (
            LocalBaseWriter(cfg) if cfg.mode == "local_base_mla" else None
        )
        self.base_k_writer = (
            LatentWriter(cfg, int(cfg.base_k_rank or 0))
            if cfg.mode == "split_base_mla" else None
        )
        self.base_v_writer = (
            LatentWriter(cfg, int(cfg.base_v_rank or 0))
            if cfg.mode == "split_base_mla" else None
        )
        self.shared_base_table = (
            SharedBaseTable(cfg, int(cfg.base_rank or 0))
            if cfg.mode == "shared_table_mla" else None
        )
        self._initialize()
        if self.local_base_writer is not None:
            self.local_base_writer.zero_added_branch()

    def _initialize(self) -> None:
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.is_meta:
                    continue
                if name.endswith(".weight") and "norm" in name:
                    parameter.fill_(1)
                    continue
                seed_name = name.replace("local_base_writer.native.", "base_writer.")
                key = int(hashlib.sha256(
                    f"{self.config.initialization_seed}:{seed_name}".encode()
                ).hexdigest()[:16], 16)
                generator = torch.Generator(device=parameter.device).manual_seed(key)
                parameter.normal_(0, self.config.initializer_std, generator=generator)
            if self.shared_base_table is not None and not self.shared_base_table.table.weight.is_meta:
                if not self.config.initial_table_path:
                    raise RuntimeError("shared_table_mla requires an initial-table artifact")
                payload = torch.load(
                    Path(self.config.initial_table_path), map_location="cpu",
                    weights_only=True, mmap=True,
                )
                value = payload["table"]
                if tuple(value.shape) != tuple(self.shared_base_table.table.weight.shape):
                    raise RuntimeError("initial-table artifact shape mismatch")
                self.shared_base_table.table.weight.copy_(value)
            if self.config.mode == "direct_embedding_mla" and not self.embedding.weight.is_meta:
                if not self.config.initial_projection_path:
                    raise RuntimeError("direct_embedding_mla requires an initial-projection artifact")
                payload = torch.load(
                    Path(self.config.initial_projection_path), map_location="cpu",
                    weights_only=True, mmap=True,
                )
                for index, layer in enumerate(self.layers):
                    attention_module = layer.attention
                    assert attention_module.token_k is not None and attention_module.token_v is not None
                    for suffix, target in (
                        ("k", attention_module.token_k.weight),
                        ("v", attention_module.token_v.weight),
                    ):
                        name = f"layers.{index}.attention.token_{suffix}.weight"
                        value = payload[name]
                        if tuple(value.shape) != tuple(target.shape):
                            raise RuntimeError(f"initial projection shape mismatch: {name}")
                        target.copy_(value)

    def _base(
        self, token_embedding: Tensor, token_ids: Tensor, segment_ids: Tensor,
    ) -> Tensor | dict[str, Tensor] | None:
        if self.base_writer is not None:
            return self.base_writer.write(token_embedding)
        if self.local_base_writer is not None:
            return self.local_base_writer.write(token_embedding, token_ids, segment_ids)
        if self.base_k_writer is not None and self.base_v_writer is not None:
            return {
                "k": self.base_k_writer.write(token_embedding),
                "v": self.base_v_writer.write(token_embedding),
            }
        if self.shared_base_table is not None:
            return self.shared_base_table.write(token_ids)
        return None

    def forward(
        self,
        input_ids: Tensor,
        segment_ids: Tensor,
        position_ids: Tensor,
        *,
        labels: Tensor | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> Tensor:
        token_embedding = self.embedding(input_ids)
        hidden = token_embedding
        cos, sin = self.rotary(position_ids, hidden.dtype)
        base = self._base(token_embedding, input_ids, segment_ids)
        for layer in self.layers:
            hidden = layer(
                hidden, token_embedding, input_ids, cos, sin, segment_ids,
                base=base, trace=trace,
            )
        logits = F.linear(self.output_norm(hidden), self.embedding.weight)
        if labels is None:
            return logits
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1), ignore_index=-100,
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_nonloop_model(
    raw: NonLoopConfig | dict[str, Any],
) -> NonLoopTransformer:
    cfg = raw if isinstance(raw, NonLoopConfig) else NonLoopConfig(**raw)
    return NonLoopTransformer(cfg)
