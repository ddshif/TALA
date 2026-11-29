#!/usr/bin/env python3
"""Token-prototype matching statistics used by functional specialization.

The NPZ input must contain equally shaped ``actual``, ``prototype`` and
``shuffled`` score arrays of shape ``[observations, candidates]``, plus a
``document_id`` vector.  Scores are centered independently within every query,
matching the frozen analysis protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def sufficient_statistics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    actual = actual.astype(np.float64) - actual.mean(axis=-1, keepdims=True)
    predicted = predicted.astype(np.float64) - predicted.mean(axis=-1, keepdims=True)
    sst = float(np.square(actual).sum())
    sse = float(np.square(actual - predicted).sum())
    return sst, sse, float("nan") if sst == 0 else 1.0 - sse / sst


def document_bootstrap(
    actual: np.ndarray, predicted: np.ndarray, document_id: np.ndarray,
    *, draws: int = 10_000, seed: int = 20_261_124,
) -> tuple[float, float]:
    documents = np.unique(document_id)
    by_document = []
    for document in documents:
        take = document_id == document
        centered_actual = actual[take].astype(np.float64)
        centered_actual -= centered_actual.mean(axis=-1, keepdims=True)
        centered_predicted = predicted[take].astype(np.float64)
        centered_predicted -= centered_predicted.mean(axis=-1, keepdims=True)
        by_document.append((
            float(np.square(centered_actual).sum()),
            float(np.square(centered_actual - centered_predicted).sum()),
        ))
    values = np.asarray(by_document, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for begin in range(0, draws, 250):
        width = min(250, draws - begin)
        selected = values[rng.integers(0, len(values), size=(width, len(values)))]
        totals = selected.sum(axis=1)
        samples[begin:begin + width] = 1.0 - totals[:, 1] / totals[:, 0]
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    data = np.load(args.scores)
    actual, prototype, shuffled = data["actual"], data["prototype"], data["shuffled"]
    if actual.shape != prototype.shape or actual.shape != shuffled.shape:
        raise ValueError("actual/prototype/shuffled arrays must have identical shape")
    sst, sse, r2 = sufficient_statistics(actual, prototype)
    _, null_sse, null_r2 = sufficient_statistics(actual, shuffled)
    low, high = document_bootstrap(
        actual, prototype, data["document_id"], draws=args.draws,
    )
    result = {
        "observations": int(actual.shape[0]), "pairs": int(actual.size),
        "sst": sst, "sse": sse, "token_prototype_r2": r2,
        "shuffled_sse": null_sse, "shuffled_token_r2": null_r2,
        "ci95_low": low, "ci95_high": high,
        "aggregation": "pooled query-centered SSE/SST",
        "uncertainty": "paired document bootstrap; not training-seed uncertainty",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
