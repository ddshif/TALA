"""Read-only packed data for the shuffled-v2 campaign.

Training rows are physically stored in final permutation order.  Every row contains
``context_length + 1`` tokens and document-start flags, so the shifted target of the last input
position is preserved even though adjacent physical rows originate from unrelated source windows.
Validation may use either this row format or the legacy contiguous-stream format.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class ShuffledPackedTokenStream:
    """A deterministic sequence-addressable packed stream described by schema v2."""

    def __init__(self, manifest_path: str | Path, split: str) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        payload = json.loads(self.manifest_path.read_text())
        if int(payload.get("schema_version", -1)) != 2:
            raise ValueError("shuffled-v2 data requires schema_version=2")
        self.context = int(payload["context_length"])
        self.eos_id = int(payload["eos_id"])
        entry = payload[split]
        self.format = str(entry["format"])
        self.sequences = int(entry["sequences"])
        self.tokens_path = self._resolve(entry["tokens"])
        self.starts_path = self._resolve(entry["document_starts"])
        self.source_ids_path: Path | None = None

        if self.format == "physical_window_rows_v2":
            self.width = self.context + 1
            expected_tokens = self.sequences * self.width * np.dtype("<u2").itemsize
            expected_starts = self.sequences * self.width
            if self.tokens_path.stat().st_size != expected_tokens:
                raise ValueError("physical token-row file size mismatch")
            if self.starts_path.stat().st_size != expected_starts:
                raise ValueError("physical document-start-row file size mismatch")
            self.tokens = np.memmap(
                self.tokens_path, dtype="<u2", mode="r", shape=(self.sequences, self.width)
            )
            self.starts = np.memmap(
                self.starts_path, dtype="u1", mode="r", shape=(self.sequences, self.width)
            )
            self.source_ids_path = self._resolve(entry["source_sequence_ids"])
            self.source_ids = np.load(self.source_ids_path, mmap_mode="r")
            if self.source_ids.shape != (self.sequences,) or not np.issubdtype(
                self.source_ids.dtype, np.integer
            ):
                raise ValueError("source sequence IDs must be a 1D integer array")
            if int(self.source_ids.min()) != 0 or int(self.source_ids.max()) != self.sequences - 1:
                raise ValueError("source sequence ID range mismatch")
            seen = np.zeros(self.sequences, dtype=np.bool_)
            seen[np.asarray(self.source_ids, dtype=np.int64)] = True
            if not bool(seen.all()):
                raise ValueError("source sequence IDs are not a bijection")
            permutation_sha256 = hashlib.sha256(self.source_ids_path.read_bytes()).hexdigest()
            if permutation_sha256 != entry["source_sequence_ids_sha256"]:
                raise ValueError("source sequence permutation hash mismatch")
        elif self.format == "contiguous_stream_v1":
            self.width = self.context + 1
            token_count = int(entry["token_count"])
            if token_count != self.sequences * self.context + 1:
                raise ValueError("contiguous token count does not match sequences/context")
            if self.tokens_path.stat().st_size != token_count * np.dtype("<u2").itemsize:
                raise ValueError("contiguous token stream size mismatch")
            if self.starts_path.stat().st_size != token_count:
                raise ValueError("contiguous document-start stream size mismatch")
            self.tokens = np.memmap(self.tokens_path, dtype="<u2", mode="r")
            self.starts = np.memmap(self.starts_path, dtype="u1", mode="r")
            self.source_ids = None
        else:
            raise ValueError(f"unsupported split format: {self.format}")

        self.identity = {
            "manifest": str(self.manifest_path),
            "manifest_sha256": hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
            "split": split,
            "format": self.format,
            "sequences": self.sequences,
            "physical_order": "final_sequence_permutation" if self.source_ids is not None else None,
            "source_sequence_ids_sha256": (
                entry.get("source_sequence_ids_sha256") if self.source_ids is not None else None
            ),
        }

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (self.manifest_path.parent / path).resolve()

    def __len__(self) -> int:
        return self.sequences

    def source_sequence_id(self, index: int) -> int:
        if not 0 <= index < self.sequences:
            raise IndexError(index)
        return index if self.source_ids is None else int(self.source_ids[index])

    def raw_window(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= index < self.sequences:
            raise IndexError(index)
        if self.format == "physical_window_rows_v2":
            tokens = np.asarray(self.tokens[index], dtype=np.int64)
            starts = np.asarray(self.starts[index], dtype=np.int64)
        else:
            offset = index * self.context
            tokens = np.asarray(self.tokens[offset : offset + self.width], dtype=np.int64)
            starts = np.asarray(self.starts[offset : offset + self.width], dtype=np.int64)
        return tokens, starts

    def window(self, index: int) -> dict[str, Tensor]:
        token_values, start_values = self.raw_window(index)
        tokens = torch.from_numpy(token_values)
        starts = torch.from_numpy(start_values).bool()
        # A packed window is an independent model sample.  Long documents may continue from the
        # previous source window, but no attention state crosses samples, so local segment/position
        # coordinates deliberately restart at the physical row boundary.
        starts[0] = True
        segment_all = starts.long().cumsum(0) - 1
        segment = segment_all[:-1]
        indices = torch.arange(self.context)
        last_start = torch.cummax(
            torch.where(starts[:-1], indices, -torch.ones_like(indices)), dim=0
        ).values
        position = indices - last_start
        targets = tokens[1:]
        loss_mask = (targets != self.eos_id) & (segment_all[1:] == segment_all[:-1])
        return {
            "input_ids": tokens[:-1],
            "targets": targets,
            "segment_ids": segment,
            "position_ids": position,
            "loss_mask": loss_mask,
        }

    def batch(self, indices: list[int]) -> dict[str, Tensor]:
        if not indices:
            raise ValueError("batch indices must be non-empty")
        rows = [self.window(index) for index in indices]
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


def masked_loss_sum(logits: Tensor, targets: Tensor, loss_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return the FP32 CE numerator and effective-target denominator."""
    if logits.shape[:2] != targets.shape or targets.shape != loss_mask.shape:
        raise ValueError("logits, targets and mask shapes do not agree")
    token_losses = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).reshape_as(targets)
    valid = loss_mask.sum()
    if int(valid) <= 0:
        raise ValueError("batch has no valid targets")
    return (token_losses * loss_mask).sum(), valid


def ddp_global_token_mean_loss(local_sum: Tensor, global_valid: Tensor, world_size: int) -> Tensor:
    """Scale a local numerator for DDP's gradient averaging.

    DDP divides the summed per-rank gradients by ``world_size``.  Multiplying each local numerator
    by ``world_size/global_valid`` therefore yields the exact gradient of the global valid-token
    mean, even when ranks contain different numbers of masked targets.
    """
    if world_size <= 0 or global_valid.numel() != 1:
        raise ValueError("invalid world size or global valid-target count")
    if not bool(global_valid > 0):
        raise ValueError("global valid-target count must be positive")
    return local_sum * float(world_size) / global_valid


def rank_microbatch_indices(
    update_index: int,
    rank: int,
    world_size: int,
    micro_batch_size: int,
    gradient_accumulation: int,
) -> list[list[int]]:
    """Return this rank's physical rows while preserving one canonical global-batch order."""
    values = (update_index, rank, world_size, micro_batch_size, gradient_accumulation)
    if any(value < 0 for value in values[:2]) or any(value <= 0 for value in values[2:]):
        raise ValueError("invalid update/rank/distributed layout")
    if rank >= world_size:
        raise ValueError("rank must be smaller than world_size")
    global_batch = world_size * micro_batch_size * gradient_accumulation
    update_start = update_index * global_batch
    return [
        list(
            range(
                update_start + (micro * world_size + rank) * micro_batch_size,
                update_start + (micro * world_size + rank + 1) * micro_batch_size,
            )
        )
        for micro in range(gradient_accumulation)
    ]
