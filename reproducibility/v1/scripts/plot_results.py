"""Validate the v1 table bundle and plot sharing and published fit frontiers."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay

from transcribe_tables import CS9, NIAH6


BUNDLE = Path(__file__).resolve().parents[1]
TABLES = BUNDLE / "paper_tables"
CONFIGS = BUNDLE.parents[1] / "configs/paper/scaling/resolved"
PALETTE = {"TALA": "#315c83", "LT-MLA": "#a36b39", "LPT-MLA": "#407968", "vanilla-LT": "#5e646c"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_tables():
    entries = json.loads((TABLES / "manifest.json").read_text())["files"]
    seen = set()
    differences = {}
    for entry in entries:
        path = TABLES / entry["path"]
        rows = read_csv(path)
        if (path.name in seen or len(rows) != entry["rows"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
            raise ValueError(f"{path.name}: manifest mismatch")
        seen.add(path.name)
        identities = [
            (row.get("paper_group"), row.get("model", row.get("architecture", row.get("group_span"))))
            for row in rows
        ]
        if len(set(identities)) != len(rows) or any(key[1] is None for key in identities):
            raise ValueError(f"{path.name}: missing or duplicate row identity")
        for columns, mean in ((CS9, "cs9_pct"), (NIAH6, "niah6_pct")):
            if set(columns).issubset(rows[0]):
                for row in rows:
                    values = [Decimal(row[column]) for column in columns]
                    published = Decimal(row[mean])
                    if not all(x.is_finite() and 0 <= x <= 100 for x in [*values, published]):
                        raise ValueError(f"{path.name}: invalid {mean} value")
                    diff = abs(sum(values) / len(values) - published)
                    if diff > Decimal("0.01"):
                        raise ValueError(f"{path.name} {row['model']}: {mean} residual {diff}")
                    differences[path.name] = max(diff, differences.get(path.name, Decimal(0)))
        if "validation_nll" in rows[0]:
            if not all(np.isfinite(float(row["validation_nll"])) and
                       float(row["validation_nll"]) > 0 for row in rows):
                raise ValueError(f"{path.name}: invalid NLL")
    print("Validated", len(seen), "table checksums, row keys and numeric checks")
    print("Largest task-mean residuals (percentage points):",
          {key: round(float(value), 6) for key, value in differences.items()})


def allocation_hulls():
    points = {family: [] for family in PALETTE}
    counts = Counter()
    keys = set()
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text())
        family = raw["paper_display_name"]
        endpoint, = raw["endpoints"]
        budget = endpoint["budget"]
        key = (family, budget, raw["layers"])
        if key in keys:
            raise ValueError(f"duplicate allocation {key}")
        keys.add(key)
        f = raw["canonical_FLOPs_per_position"]
        d = endpoint["processed_positions"]
        if not np.isclose(f * d, endpoint["actual_C"], rtol=1e-9, atol=0):
            raise ValueError(f"compute accounting mismatch: {path.name}")
        points[family].append([f / 1e9, d / 1e10])
        counts[family, budget] += 1
    expected = {"C1": 6, "C2": 6, "C3": 6, "C4": 5}
    if counts != {(family, budget): count for family in PALETTE for budget, count in expected.items()}:
        raise ValueError(f"unexpected registered allocation counts: {counts}")
    return {family: Delaunay(np.log(data)) for family, data in points.items()}


def plot_sharing(output):
    rows = read_csv(TABLES / "sharing_span.csv")
    span = [int(row["group_span"]) for row in rows]
    nll = [float(row["validation_nll"]) for row in rows]
    cache = [int(row["persistent_kv_bytes_per_token"]) / 1024 for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    axes[0].plot(span, nll, ".-", color=PALETTE["TALA"])
    axes[0].set_ylabel("Validation NLL")
    base = np.array([int(row["base_banks"]) * 448 * 2 / 1024 for row in rows])
    stage = 12 * 4 * 112 * 2 / 1024
    position = np.array(cache) - base - stage
    axes[1].bar(span, base, color=PALETTE["LT-MLA"], label="Base")
    axes[1].bar(span, stage, bottom=base, color=PALETTE["TALA"], label="Stage")
    axes[1].bar(span, position, bottom=base + stage, color="#a8adb3", label="Position")
    axes[1].legend(frameon=False, ncols=3, fontsize=8)
    axes[1].set_ylabel("Persistent KV (KiB/token)")
    for axis in axes:
        axis.set_xticks(span)
        axis.set_xlabel("Base sharing span (physical layers)")
        axis.grid(axis="y", alpha=.2)
    fig.savefig(output / "sharing-span.svg")
    plt.close(fig)


def plot_frontiers(output, fit_output):
    hulls = allocation_hulls()
    coefficients = "v1 Table 10 rounded coefficients"
    rows = read_csv(TABLES / "published_fit.csv")
    if fit_output is not None:
        fitted = json.loads(fit_output.read_text())["families"]
        rows = [dict(architecture=row["paper_display_name"], **row) for row in fitted.values()]
        coefficients = "re-fitted coefficients from approved original endpoint aggregates"
    c = np.geomspace(.3, 30, 1200)
    fig, axis = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    summary = {}
    for row in rows:
        name = row["architecture"]
        e, a, k, alpha, beta = (float(row[key]) for key in ("E", "A", "K", "alpha", "beta"))
        q = (alpha * a / (beta * k)) ** (1 / (alpha + beta))
        gamma = alpha * beta / (alpha + beta)
        h = a * q**-alpha + k * q**beta
        y = e + h * c**-gamma
        f = q * c**(beta / (alpha + beta))
        in_hull = hulls[name].find_simplex(np.log(np.column_stack((f, c / f)))) >= 0
        axis.plot(c * 10, np.where(in_hull, y, np.nan), color=PALETTE[name], label=name)
        axis.plot(c * 10, np.where(in_hull, np.nan, y), "--", color=PALETTE[name])
        target = (h / (2.65 - e)) ** (1 / gamma)
        f_target = q * target**(beta / (alpha + beta))
        summary[name] = {
            "training_eflops_at_2.65": float(target * 10),
            "extrapolated": bool(hulls[name].find_simplex(np.log([f_target, target / f_target])) < 0),
        }
    anchor = summary["TALA"]["training_eflops_at_2.65"]
    for value in summary.values():
        value["tala_compute_saving_pct"] = 100 * (1 - anchor / value["training_eflops_at_2.65"])
    axis.axhline(2.65, linewidth=1, color="#777", alpha=.4)
    axis.set(xscale="log", xlabel="Training compute (EFLOPs)", ylabel="Fitted validation NLL")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(output / ("refit-frontiers.svg" if fit_output else "published-fit-frontiers.svg"))
    plt.close(fig)
    report = {"source": coefficients + " and public resolved allocation coordinates",
              "source_kind": "derived", "target_nll": 2.65, "results": summary}
    report_name = "refit-target.json" if fit_output else "frontier-target.json"
    (output / report_name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def curve_array(rows):
    return np.array([(float(r["cumulative_flops"]), float(r["ema_loss"])) for r in rows])


def plot_training(output, aggregate_dir):
    rows = read_csv(aggregate_dir / "training_curves.csv")
    stable = {}
    fig, axis = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    for architecture, color in PALETTE.items():
        model = sorted((row for row in rows if row["paper_display_name"] == architecture),
                       key=lambda row: int(row["step"]))
        stable[architecture] = curve_array([row for row in model if row["phase"] == "STABLE"])
        decay = curve_array([row for row in model if row["phase"] == "COOLDOWN"])
        x, y = stable[architecture].T
        axis.plot(x / 1e20, y, color=color, label=architecture)
        x, y = np.vstack((stable[architecture][-1], decay)).T
        axis.plot(x / 1e20, y, "--", color=color)
    # Figure 5 shows the matched-compute comparison at 1.9e20 FLOPs.
    # Interpolate both downward crossings and mark the later one shown in Figure 5.
    budget = 1.9e20
    baseline_x, baseline_y = stable["vanilla-LT"].T
    tala_x, tala_y = stable["TALA"].T
    if budget > min(baseline_x[-1], tala_x[-1]):
        raise ValueError("comparison budget is outside the shared stable phase")
    reference = np.interp(budget, baseline_x, baseline_y)
    at_budget = np.interp(budget, tala_x, tala_y)
    indices = np.flatnonzero((tala_y[1:] <= reference) & (tala_y[:-1] > reference)) + 1
    crossings = [np.interp(reference, tala_y[i-1:i+1][::-1], tala_x[i-1:i+1][::-1])
                 for i in indices]
    crossing = crossings[-1]
    ratio = budget / crossing
    axis.annotate("", (crossing / 1e20, reference), (budget / 1e20, reference),
                  arrowprops={"arrowstyle": "<->", "color": "#265f63"})
    axis.annotate("", (budget / 1e20, at_budget), (budget / 1e20, reference),
                  arrowprops={"arrowstyle": "<->", "color": "#265f63"})
    axis.text(1.28, reference + .026, f"{ratio:.2f}× at matched NLL", color="#265f63")
    axis.set(xlim=(.27, 3.04), ylim=(2.48, 3.19), xlabel="Training FLOPs (×10²⁰)",
             ylabel="Smoothed training NLL")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(output / "training-trajectories.svg")
    plt.close(fig)
    comparison = {
        "source_kind": "derived",
        "method": "interpolation at 1.9e20 FLOPs; later TALA downcrossing shown in Figure 5",
        "reference_nll": float(reference),
        "matched_compute_delta_nll": float(at_budget - reference),
        "matched_nll_flop_ratio": float(ratio),
        "downcrossing_flop_ratios": [float(budget / value) for value in crossings],
    }
    (output / "training-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison))


def plot_sweeps(output, aggregate_dir):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    for index, study in enumerate(("recursion_depth", "kv_compression")):
        rows = read_csv(aggregate_dir / f"{study}.csv")
        for family in ("LT-MLA", "TALA"):
            key = "loops" if index == 0 else "kv_bytes_token_model"
            x = sorted((float(r[key]), float(r["nll"]))
                       for r in rows if r["architecture"] == family)
            horizontal, nll = np.array(x).T
            axes[index].plot(horizontal if index == 0 else horizontal / 1024,
                             nll, ".-", label=family, color=PALETTE[family])
        axes[index].set_ylabel("Validation NLL")
    axes[0].set(xlabel="Recursions", xticks=[2, 4, 8])
    axes[1].set(xlabel="Persistent KV (KiB/token)", xscale="log")
    paired = sorted(read_csv(aggregate_dir / "kv_compression_paired.csv"),
                    key=lambda row: int(row["nominal_compression_x"]))
    x = [int(row["nominal_compression_x"]) for row in paired]
    delta, low, high = np.array([[float(r[key]) for r in paired]
                                 for key in ("delta_ce", "ci_low", "ci_high")])
    axes[2].errorbar(x, delta, yerr=[delta-low, high-delta], fmt="o-",
                     color=PALETTE["TALA"], capsize=2)
    axes[2].set(xlabel="Nominal compression (×)", ylabel="LT-MLA minus TALA NLL", xticks=x)
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.savefig(output / "recursion-and-compression.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="write figures and derived values here")
    parser.add_argument("--fit-parameters", type=Path, help="use output from analysis/fit_scaling.py")
    parser.add_argument("--aggregate-dir", type=Path, help="read local CSVs for Figures 5 and 6")
    args = parser.parse_args()
    validate_tables()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_sharing(args.output_dir)
        plot_frontiers(args.output_dir, args.fit_parameters)
        if args.aggregate_dir is not None:
            plot_training(args.output_dir, args.aggregate_dir)
            plot_sweeps(args.output_dir, args.aggregate_dir)


if __name__ == "__main__":
    main()
