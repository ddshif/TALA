"""Self-contained quick-start checkpoint format.

Paper checkpoint conversion is deliberately separate and remains gated by the
historical key/state audit.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    value = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(value, dict):
        raise TypeError("checkpoint payload must be a mapping")
    return value
