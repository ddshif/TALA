#!/usr/bin/env python3
"""Aggregate causal soft-bank snapshots without bundled experiment data.

Input is the JSON snapshot emitted by the discovery implementation: each row
contains ``layer``, ``reader``, ``head``, ``rho_k`` and ``rho_v``.  The proxy
counts union usage across legal readers; it is not a physical-cache measure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def soft_bank_proxy(rows: list[dict], recursions: int = 4) -> tuple[float, list[dict]]:
    grouped: dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for row in rows:
        layer, head, reader = int(row["layer"]), int(row["head"]), int(row["reader"])
        grouped.setdefault((layer, head), {})[reader] = (
            np.asarray(row["rho_k"], dtype=np.float64),
            np.asarray(row["rho_v"], dtype=np.float64),
        )
    cells = []
    for (layer, head), readers in sorted(grouped.items()):
        usage = []
        for source in range(1, recursions + 1):
            terms = []
            for reader in range(source, recursions + 1):
                rho_k, rho_v = readers[reader]
                terms.append((1.0 - rho_k[source - 1]) * (1.0 - rho_v[source - 1]))
            usage.append(1.0 - float(np.prod(terms)))
        cells.append({
            "layer": layer, "head": head,
            **{f"source_{index + 1}_union_usage": value for index, value in enumerate(usage)},
            "soft_bank_proxy": float(np.sum(usage)),
        })
    return float(np.mean([cell["soft_bank_proxy"] for cell in cells])), cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    proxy, rows = soft_bank_proxy(snapshot["rows"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({
        "soft_bank_proxy": proxy,
        "physical_banks": 4,
        "warning": "the differentiable proxy is not physical cache reduction",
    }, indent=2))


if __name__ == "__main__":
    main()
