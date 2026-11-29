#!/usr/bin/env python3
"""Create a deterministic, license-free packed fixture for the quick start."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--sequences", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=257)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)
    width = args.context + 1
    tokens = rng.integers(1, args.vocab_size, size=(args.sequences, width), dtype=np.uint16)
    starts = np.zeros((args.sequences, width), dtype=np.uint8)
    starts[:, 0] = 1; starts[:, width // 2] = 1
    source_ids = np.arange(args.sequences, dtype=np.int64)
    token_path = args.output / "train.tokens.u16"; start_path = args.output / "train.starts.u8"; id_path = args.output / "train.ids.npy"
    tokens.tofile(token_path); starts.tofile(start_path); np.save(id_path, source_ids)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 2, "context_length": args.context, "eos_id": 0,
        "train": {
            "format": "physical_window_rows_v2", "sequences": args.sequences,
            "tokens": token_path.name, "document_starts": start_path.name,
            "source_sequence_ids": id_path.name,
            "source_sequence_ids_sha256": digest(id_path),
        },
    }
    (args.output / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output / "dataset.json")


if __name__ == "__main__":
    main()
