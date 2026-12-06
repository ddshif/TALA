"""Check reconciled v1 aggregates against their public tables and protocols."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "paper_tables"
BUDGETS = {"C1": 3e18, "C2": 1e19, "C3": 3e19, "C4": 1e20}
FAMILIES = {"TALA", "LT-MLA", "LPT-MLA", "vanilla-LT"}
# Pin the exact v1 endpoint export independently of the generated manifest.
ISOFLOPS_V1_SHA256 = "ac3709df1b26b65c8d132417b613ad3e4838123b9eea49194ad4982af3792544"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_release(directory):
    entries = json.loads((directory / "manifest.json").read_text())["files"]
    names = [entry["path"] for entry in entries]
    require(len(names) == len(set(names)), "duplicate aggregate filename in manifest")
    require(set(names) == {path.name for path in directory.iterdir() if path.name != "manifest.json"},
            f"{directory.name} differs from its release manifest")
    for entry in entries:
        path = directory / entry["path"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path.name)
        require(len(read(path)) == entry["rows"], path.name)
    print(f"Verified {len(entries)} {directory.name} file checksums and row counts")


def verify_endpoints(endpoints):
    grouped = defaultdict(dict)
    maxima = {}
    require(hashlib.sha256(endpoints.read_bytes()).hexdigest() == ISOFLOPS_V1_SHA256,
            "IsoFLOPs export differs from the approved 92 v1 endpoints")
    for row in read(endpoints):
        name, budget = row["architecture"], row["budget"]
        key = (budget, int(row["depth"]))
        require(name in FAMILIES and budget in BUDGETS and name not in grouped[key], key)
        f = float(row["canonical_flops_per_position"])
        d = int(row["processed_positions"])
        c = float(row["actual_train_flops"])
        nll = float(row["validation_nll"])
        require(f > 0 and d > 0 and math.isfinite(nll) and nll > 0, row)
        require(math.isclose(f * d, c, rel_tol=1e-9), key)
        require(math.isclose(c, BUDGETS[budget], rel_tol=0.001), key)
        grouped[key][name] = nll
        maxima[name, budget] = min(maxima.get((name, budget), (math.inf, 0)), (nll, key[1]))
    require(Counter(budget for budget, _ in grouped) == {"C1": 6, "C2": 6, "C3": 6, "C4": 5},
            "unexpected number of distinct settings")
    for key, values in grouped.items():
        require(values.keys() == FAMILIES, key)
        require(values["TALA"] == min(values.values()), key)
    selected = set()
    for row in read(TABLES / "isoflops_selected.csv"):
        budget = tuple(BUDGETS)[["3× 10^18 FLOPs", "10^19 FLOPs",
                                 "3× 10^19 FLOPs", "10^20 FLOPs"].index(row["paper_group"])]
        key = (row["model"].rstrip("†"), budget)
        require(key in maxima and key not in selected, "unexpected or duplicate Table 1 selection")
        selected.add(key)
        nll, depth = maxima[key]
        require(depth == int(row["physical_layers"]) and abs(nll - float(row["validation_nll"])) <= .0005,
                "Table 1 minimum differs from the release")
    require(selected == maxima.keys(), "missing Table 1 selections")
    print("Verified the exact 92 v1 endpoints, 23 matched NLL rankings and 16 Table 1 minima")


def verify_metrics(directory):
    fixed = {r["paper_display_name"]: r for r in read(directory / "fixed_depth_metrics.csv")}
    resource = {r["model"]: r for r in read(TABLES / "looped_20b_resources.csv")}
    require(fixed.keys() <= resource.keys(), "resource row identity")
    by_model = defaultdict(dict)
    for row in read(directory / "fixed_depth_task_scores.csv"):
        name = row["paper_display_name"]
        task = row["task_id"]
        require(name in fixed and task not in by_model[name], "duplicate or unknown fixed-depth score")
        score = float(row["score_percent"])
        require(0 <= score <= 100 and int(row["observed_n"]) > 0, "invalid fixed-depth score")
        by_model[name][task] = (row["task_family"], score)
    for name, row in fixed.items():
        expected = resource[name]
        for original, published, divisor, tolerance in (
            ("unique_parameters", "unique_params_m", 1e6, .0005),
            ("actual_train_flops", "training_eflops", 1e18, .0005),
            ("persistent_kv_bytes_per_token_model_at_4k", "kv_bytes_per_token_per_physical_layer", 18, .0005),
            ("formal_dev_nll", "validation_nll", 1, .0005),
            ("avg9_fraction", "cs9_pct", .01, .005),
            ("avg6_fraction", "niah6_pct", .01, .005),
        ):
            require(abs(float(row[original]) / divisor - float(expected[published])) <= tolerance + 1e-10,
                    f"{name}: {published}")
        for count, field, family in [(9, "avg9_fraction", "Commonsense9"), (6, "avg6_fraction", "RULER6@4096")]:
            values = [score for task_family, score in by_model[name].values() if task_family == family]
            require(len(values) == count and abs(mean(values) - 100 * float(row[field])) < 1e-6,
                    f"{name}: {family} mean differs from endpoint ledger")
    for source, paper in zip(sorted(read(directory / "sharing_span_results.csv"), key=lambda r: int(r["group_span"])),
                             read(TABLES / "sharing_span.csv"), strict=True):
        require(source["group_span"] == paper["group_span"] and
                source["kv_bytes_token_model"] == paper["persistent_kv_bytes_per_token"] and
                abs(float(source["nll"]) - float(paper["validation_nll"])) <= .0005, "Table 5")
    print("Reconciled Table 2/6 resources and 105 downstream scores plus all Table 5 endpoints")


def verify_curves(directory):
    curves = defaultdict(list)
    for row in read(directory / "training_curves.csv"):
        curves[row["paper_display_name"]].append(row)
    require(curves.keys() == FAMILIES, "Figure 5 model identities")
    for name, rows in curves.items():
        rows.sort(key=lambda row: int(row["step"]))
        ema = float(rows[0]["raw_loss"])
        prev = (0, 0, 0.)
        phases = []
        for row in rows:
            current = (int(row["step"]), int(row["tokens"]), float(row["cumulative_flops"]))
            require(all(b > a for a, b in zip(prev, current)), f"{name}: curve order")
            raw = float(row["raw_loss"])
            require(math.isfinite(raw) and raw > 0, f"{name}: raw NLL")
            ema = .98 * ema + .02 * raw
            require(math.isclose(ema, float(row["ema_loss"]), abs_tol=1e-9, rel_tol=0), f"{name}: EMA")
            prev = current
            if not phases or phases[-1] != row["phase"]:
                phases.append(row["phase"])
        require(phases == ["STABLE", "COOLDOWN"] and prev[:2] == (38147, 20000014336), name)
    print("Recomputed EMA β=0.98 for four trajectories and verified phase boundaries and final steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, help="also validate a local aggregate bundle")
    parser.add_argument("--endpoints", type=Path, help="also validate a supplied v1 endpoint export")
    args = parser.parse_args()
    verify_release(DATA)
    verify_release(TABLES)
    if args.endpoints is not None:
        verify_endpoints(args.endpoints)
    if args.aggregate_dir is not None:
        verify_release(args.aggregate_dir)
        verify_metrics(args.aggregate_dir)
        verify_curves(args.aggregate_dir)
