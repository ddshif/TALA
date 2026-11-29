"""Deterministically regenerate the two published non-loop init artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F


def _initial_weight(name: str, shape: tuple[int, ...]) -> torch.Tensor:
    key = int(hashlib.sha256(f"20261027:{name}".encode()).hexdigest()[:16], 16)
    generator = torch.Generator(device="cpu").manual_seed(key)
    return torch.empty(shape, dtype=torch.float32).normal_(0.0, 0.02, generator=generator)


def prepare_nonloop_initialization(
    output_directory: Path,
    *,
    vocab_size: int = 50_257,
    hidden_size: int = 1_152,
    base_rank: int = 864,
    num_layers: int = 18,
) -> dict[str, Path]:
    """Write deterministic initialization inputs, not trained checkpoints."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    embedding = _initial_weight("embedding.weight", (vocab_size, hidden_size))
    down = _initial_weight("base_writer.down.weight", (base_rank, hidden_size))
    table_path = output_directory / "TALA_LEARNED_TABLE_INITIALIZATION.pt"
    torch.save({"table": F.linear(embedding, down)}, table_path)
    projections = {}
    for index in range(num_layers):
        for suffix, target in (("up_k", "k"), ("up_v", "v")):
            up = _initial_weight(
                f"layers.{index}.attention.base_decoder.{suffix}.weight",
                (hidden_size, base_rank),
            )
            projections[f"layers.{index}.attention.token_{target}.weight"] = up @ down
    projection_path = output_directory / "MLA_DIRECTKV_INITIALIZATION.pt"
    torch.save(projections, projection_path)
    return {"table": table_path, "projections": projection_path}
