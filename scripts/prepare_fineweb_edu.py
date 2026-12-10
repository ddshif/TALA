#!/usr/bin/env python3
"""Prepare a deterministic GPT-2 packed FineWeb-Edu stream."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tala.data.prepare_fineweb_edu import prepare_fineweb_edu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences", type=int, required=True)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--context-length", type=int, default=4_096)
    parser.add_argument("--shuffle-seed", type=int, default=20_261_027)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--batch-rows", type=int, default=1_024)
    args = parser.parse_args()
    files = sorted(args.input_dir.resolve().glob("*.parquet"))
    if not files:
        parser.error("--input-dir contains no parquet files")
    manifest = prepare_fineweb_edu(
        input_files=files,
        output_dir=args.output_dir,
        sequences=args.sequences,
        context_length=args.context_length,
        shuffle_seed=args.shuffle_seed,
        id_column=args.id_column,
        text_column=args.text_column,
        batch_rows=args.batch_rows,
        split=args.split,
    )
    print(manifest)


if __name__ == "__main__":
    main()
