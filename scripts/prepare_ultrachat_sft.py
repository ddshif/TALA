#!/usr/bin/env python3
"""Prepare assistant-only UltraChat blocks from a local dataset snapshot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tala.data.prepare_ultrachat_sft import DEV_ROWS, TRAIN_ROWS, prepare_ultrachat_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=TRAIN_ROWS)
    parser.add_argument("--dev-rows", type=int, default=DEV_ROWS)
    args = parser.parse_args()
    print(prepare_ultrachat_sft(
        args.raw_root, args.output_dir, train_rows=args.train_rows, dev_rows=args.dev_rows,
    ))


if __name__ == "__main__":
    main()
