#!/usr/bin/env python3
"""Fit the paper's four-family scaling surface to a user-supplied endpoint CSV.

Original endpoint measurements are deliberately not distributed in the public
source candidate.  The input schema is documented by ``--help`` and the paper
reproduction guide.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares


FAMILIES = ("VANILLA_LT", "LT_MLA", "LPT_MLA", "TALA")
DISPLAY = {
    "VANILLA_LT": "vanilla-LT",
    "LT_MLA": "LT-MLA",
    "LPT_MLA": "LPT-MLA",
    "TALA": "TALA",
}
LOWER = np.array([1.0, 1.0e-8, 1.0e-8, 0.01, 0.01], dtype=np.float64)
EXPONENT_UPPER = 1.2
HUBER_DELTA = 1.0e-3
STARTS = 48
SEED = 20261129


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def model(parameters: np.ndarray, f: np.ndarray, d: np.ndarray) -> np.ndarray:
    e, a, k, alpha, beta = parameters
    return e + a * f ** (-alpha) + k * d ** (-beta)


def fit_family(rows: list[dict[str, str]], seed: int) -> dict:
    f = np.asarray(
        [float(row["canonical_flops_per_position"]) / 1.0e9 for row in rows],
        dtype=np.float64,
    )
    d = np.asarray(
        [float(row["processed_positions"]) / 1.0e10 for row in rows],
        dtype=np.float64,
    )
    nll = np.asarray([float(row["validation_nll"]) for row in rows], dtype=np.float64)
    upper = np.array(
        [float(nll.min()) * 0.999, 100.0, 100.0, EXPONENT_UPPER, EXPONENT_UPPER],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    solutions = []

    def residual(parameters: np.ndarray) -> np.ndarray:
        prediction = model(parameters, f, d)
        return np.log(prediction) - np.log(nll)

    for _ in range(STARTS):
        initial = np.array(
            [
                generator.uniform(1.5, float(nll.min()) * 0.99),
                10.0 ** generator.uniform(-3.0, 1.0),
                10.0 ** generator.uniform(-3.0, 1.0),
                10.0 ** generator.uniform(math.log10(0.01), math.log10(EXPONENT_UPPER)),
                10.0 ** generator.uniform(math.log10(0.01), math.log10(EXPONENT_UPPER)),
            ],
            dtype=np.float64,
        )
        solutions.append(
            least_squares(
                residual,
                initial,
                bounds=(LOWER, upper),
                loss="huber",
                f_scale=HUBER_DELTA,
                max_nfev=100_000,
                xtol=1.0e-13,
                ftol=1.0e-13,
                gtol=1.0e-13,
            )
        )
    best = min(solutions, key=lambda solution: solution.cost)
    prediction = model(best.x, f, d)
    error = prediction - nll
    return {
        "parameters": best.x,
        "cost": float(best.cost),
        "optimality": float(best.optimality),
        "nfev": int(best.nfev),
        "success": bool(best.success),
        "rmse_nll": float(np.sqrt(np.mean(error**2))),
        "mae_nll": float(np.mean(np.abs(error))),
        "max_abs_nll": float(np.max(np.abs(error))),
        "num_points": len(rows),
    }


def frontier(parameters: np.ndarray, compute_c: float) -> tuple[float, float, float]:
    """Return (NLL, f=F/1e9, d=D/1e10) for c=C/1e19."""
    e, a, k, alpha, beta = parameters
    f = ((alpha * a) / (beta * k) * compute_c**beta) ** (
        1.0 / (alpha + beta)
    )
    d = compute_c / f
    nll = e + a * f ** (-alpha) + k * d ** (-beta)
    return float(nll), float(f), float(d)


def invert_frontier(parameters: np.ndarray, target_nll: float) -> float:
    def equation(log_c: float) -> float:
        return frontier(parameters, math.exp(log_c))[0] - target_nll

    return math.exp(brentq(equation, math.log(1.0e-4), math.log(1.0e6)))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="endpoint CSV supplied by the user; original paper results are not bundled",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/scaling_fit"),
    )
    args = parser.parse_args()
    rows = read_rows(args.input)
    if len(rows) != 92:
        raise ValueError(f"expected 92 endpoint rows, found {len(rows)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fits = {}
    fit_json = {
        "schema_version": 1,
        "fit_id": "FINAL_92_HUBER_LOGNLL_DELTA1E3_48START",
        "formula": "L=E+A*(F/1e9)^(-alpha)+K*(D/1e10)^(-beta)",
        "residual": "log(predicted_NLL)-log(observed_NLL)",
        "loss": "scipy.optimize.least_squares huber",
        "huber_delta": HUBER_DELTA,
        "starts": STARTS,
        "seed": SEED,
        "bounds": {
            "lower": LOWER.tolist(),
            "upper": ["0.999*min_family_NLL", 100.0, 100.0, 1.2, 1.2],
        },
        "input_rows": 92,
        "historical_lpt_note": (
            "All 23 historical shuffled-v2 LPT observations are retained in the "
            "final descriptive fit. C4/L16 is outside the byte-verified common "
            "prefix and remains explicitly flagged in endpoints_92.csv."
        ),
        "families": {},
    }
    for index, family in enumerate(FAMILIES):
        family_rows = [row for row in rows if row["internal_family"] == family]
        result = fit_family(family_rows, SEED + index)
        fits[family] = result["parameters"]
        e, a, k, alpha, beta = result.pop("parameters")
        fit_json["families"][family] = {
            "paper_display_name": DISPLAY[family],
            "E": float(e),
            "A": float(a),
            "K": float(k),
            "alpha": float(alpha),
            "beta": float(beta),
            **result,
        }

    target = 2.65
    target_rows = []
    target_compute = {}
    for family in FAMILIES:
        c = invert_frontier(fits[family], target)
        target_compute[family] = c
        target_rows.append(
            {
                "target_nll": target,
                "internal_family": family,
                "paper_display_name": DISPLAY[family],
                "compute_c_1e19": repr(c),
                "compute_eflops": repr(c * 10.0),
                "saving_vs_family_fraction": (
                    "0.0" if family == "TALA" else repr(1.0 - target_compute.get("TALA", c) / c)
                ),
                "outside_observed_3_to_100_EF": c * 10.0 > 100.0,
            }
        )
    tala_c = target_compute["TALA"]
    for row in target_rows:
        family = row["internal_family"]
        row["saving_vs_family_fraction"] = repr(
            0.0 if family == "TALA" else 1.0 - tala_c / target_compute[family]
        )
    write_csv(
        args.output_dir / "target_nll_2p65.csv",
        target_rows,
        [
            "target_nll",
            "internal_family",
            "paper_display_name",
            "compute_c_1e19",
            "compute_eflops",
            "saving_vs_family_fraction",
            "outside_observed_3_to_100_EF",
        ],
    )

    sample_rows = []
    for compute_ef in np.geomspace(1.0, 300.0, 401):
        c = float(compute_ef / 10.0)
        for family in FAMILIES:
            nll, f, d = frontier(fits[family], c)
            sample_rows.append(
                {
                    "internal_family": family,
                    "paper_display_name": DISPLAY[family],
                    "compute_eflops": repr(float(compute_ef)),
                    "frontier_nll": repr(nll),
                    "optimal_flops_per_position": repr(f * 1.0e9),
                    "optimal_processed_positions": repr(d * 1.0e10),
                    "within_observed_compute_range": 3.0 <= compute_ef <= 100.0,
                }
            )
    write_csv(
        args.output_dir / "frontier_samples.csv",
        sample_rows,
        [
            "internal_family",
            "paper_display_name",
            "compute_eflops",
            "frontier_nll",
            "optimal_flops_per_position",
            "optimal_processed_positions",
            "within_observed_compute_range",
        ],
    )
    (args.output_dir / "fit_parameters.json").write_text(
        json.dumps(fit_json, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"fit": fit_json, "target": target_rows}, indent=2))


if __name__ == "__main__":
    main()
