"""Warmup-stable-decay schedule with explicit update indexing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WSDConfig:
    peak_lr: float
    final_lr: float
    warmup_steps: int
    decay_start_step: int
    total_steps: int

    def __post_init__(self) -> None:
        if not (0 < self.final_lr <= self.peak_lr):
            raise ValueError("require 0 < final_lr <= peak_lr")
        if not (0 <= self.warmup_steps <= self.decay_start_step < self.total_steps):
            raise ValueError("require warmup <= decay_start < total_steps")


def learning_rate_for_step(config: WSDConfig, step: int) -> float:
    """Return the LR applied by the one-indexed optimizer update ``step``."""
    if step < 1 or step > config.total_steps:
        raise ValueError("step outside configured training interval")
    if config.warmup_steps and step <= config.warmup_steps:
        return config.peak_lr * step / config.warmup_steps
    if step <= config.decay_start_step:
        return config.peak_lr
    decay_steps = config.total_steps - config.decay_start_step
    progress = (step - config.decay_start_step) / decay_steps
    return config.peak_lr + progress * (config.final_lr - config.peak_lr)
