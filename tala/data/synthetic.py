"""Deterministic packed-document fixtures for installation and regression tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedBatch:
    input_ids: Tensor
    segment_ids: Tensor
    position_ids: Tensor
    labels: Tensor

    @property
    def processed_positions(self) -> int:
        return self.input_ids.numel()

    @property
    def valid_targets(self) -> int:
        return int((self.labels != -100).sum().item())


def synthetic_packed_batch(
    *,
    vocab_size: int,
    sequence_length: int,
    batch_size: int,
    seed: int,
    step: int,
    device: torch.device | str,
) -> PackedBatch:
    """Create reproducible multi-document next-token data.

    The fixture intentionally contains varying document lengths, resets
    positions at every boundary, and masks targets whose successor belongs to
    another document.  It is for correctness and quick-start testing only.
    """
    if vocab_size < 8 or sequence_length < 8 or batch_size <= 0:
        raise ValueError("fixture requires vocab_size>=8, sequence_length>=8, batch_size>0")
    generator = torch.Generator(device="cpu").manual_seed(seed + 1_000_003 * step)
    input_ids = torch.randint(
        1, vocab_size, (batch_size, sequence_length), generator=generator
    )
    segment_ids = torch.empty((batch_size, sequence_length), dtype=torch.long)
    position_ids = torch.empty_like(segment_ids)
    for batch in range(batch_size):
        cursor = 0
        segment = 0
        while cursor < sequence_length:
            low = max(3, sequence_length // 8)
            high = max(low + 1, sequence_length // 3 + 1)
            length = int(torch.randint(low, high, (), generator=generator).item())
            end = min(sequence_length, cursor + length)
            segment_ids[batch, cursor:end] = segment
            position_ids[batch, cursor:end] = torch.arange(end - cursor)
            cursor = end
            segment += 1
    labels = torch.full_like(input_ids, -100)
    same_document = segment_ids[:, :-1] == segment_ids[:, 1:]
    labels[:, :-1] = torch.where(same_document, input_ids[:, 1:], -100)
    return PackedBatch(
        input_ids=input_ids.to(device),
        segment_ids=segment_ids.to(device),
        position_ids=position_ids.to(device),
        labels=labels.to(device),
    )
