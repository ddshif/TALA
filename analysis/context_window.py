#!/usr/bin/env python3
"""Aggregate paired per-document context-window interventions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired_window_summary(
    rows: list[dict[str, str]], *, full_label: str = "FULL",
    draws: int = 10_000, seed: int = 20_261_122,
) -> list[dict]:
    grouped: dict[tuple[str, str], dict[int, tuple[float, int]]] = {}
    for row in rows:
        grouped.setdefault((row["model"], row["window"]), {})[int(row["document_id"])] = (
            float(row["nll_sum"]), int(row["valid_targets"]),
        )
    output = []
    rng = np.random.default_rng(seed)
    for (model, window), table in sorted(grouped.items()):
        full = grouped.get((model, full_label))
        if full is None:
            raise ValueError(f"{model} has no {full_label} control")
        documents = np.asarray(sorted(set(table) & set(full)), dtype=np.int64)
        if not len(documents):
            raise ValueError(f"{model}/{window} has no paired documents")
        restricted = np.asarray([table[int(doc)] for doc in documents], dtype=np.float64)
        reference = np.asarray([full[int(doc)] for doc in documents], dtype=np.float64)
        point = restricted[:, 0].sum() / restricted[:, 1].sum()
        full_point = reference[:, 0].sum() / reference[:, 1].sum()
        samples = np.empty(draws, dtype=np.float64)
        for begin in range(0, draws, 250):
            width = min(250, draws - begin)
            take = rng.integers(0, len(documents), size=(width, len(documents)))
            a = restricted[take].sum(axis=1); b = reference[take].sum(axis=1)
            samples[begin:begin + width] = a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1]
        output.append({
            "model": model, "window": window, "documents": len(documents),
            "valid_targets": int(restricted[:, 1].sum()),
            "nll": float(point), "full_nll": float(full_point),
            "delta_nll_vs_full": float(point - full_point),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-document", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    with args.per_document.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = paired_window_summary(rows, draws=args.draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
