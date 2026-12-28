"""Plan or run both sides of a paper comparison, one model in memory at a time."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys

from .. import hub
from ..evaluation.tasks import COMMONSENSE9, RULER6, RULER13, TASK_SPECS

BASE = ("tala_l26_100b", "lt_mla_l26_100b")
SUITES = {"dev100m": (), "commonsense9": COMMONSENSE9, "ruler13": RULER13, "ruler6": RULER6}


def pair(suite, names=None):
    if names is None:
        names = ["sft_" + x for x in BASE] if suite == "ruler13" else (
            ("tala", "lt-mla") if suite == "ruler6" else BASE)
    rows = [hub.resolve(name) for name in names]
    for row in rows:
        hub.validate(row)
    if len({r["id"] for r in rows}) != 2:
        raise ValueError("choose two distinct checkpoints")
    if suite == "ruler13" and any(r["stage"] != "sft" for r in rows):
        raise ValueError("the paper's RULER-13 comparison requires both UltraChat SFT models")
    if suite != "ruler13" and any(r["stage"] == "sft" for r in rows):
        raise ValueError("use base weights for this paper comparison")
    if suite == "dev100m" and {r["id"] for r in rows} != set(BASE):
        raise ValueError("DEV100M compares the two 100B base models")
    return rows


def metric(suite, report, limited):
    """Do not turn smoke runs with partial populations into paper scores."""
    if suite == "dev100m":
        if (report["status"] != "COMPLETE" or not math.isfinite(report["nll"])
                or report["valid_targets"] <= 0 or report["sequence_range"][0] != 0
                or (not limited and report["sequence_range"][1] != 24415)):
            raise ValueError("invalid DEV evaluation")
        return float(report["nll"]), report["valid_targets"]
    values, counts = [], {}
    for task in SUITES[suite]:
        spec = TASK_SPECS[task]
        count = report["n-samples"][task]["effective"]
        if count <= 0 or (not limited and count != spec.expected_samples):
            raise ValueError(f"population mismatch for {task}: {count}")
        value = report["results"][task][spec.metric + ",none"]
        if not 0 <= value <= 1:
            raise ValueError(f"invalid metric for {task}")
        counts[task] = count
        values.append(value)
    return 100 * sum(values) / len(values), counts


def command(args, source, dest):
    backend = "reference" if args.device == "cpu" else args.backend
    device = ["--device", args.device, "--backend", backend, "--release", str(source), "--aggregate-only"]
    if args.suite == "dev100m":
        return [sys.executable, "-m", "tala.cli.evaluate", *device,
                "--data-manifest", str(args.data_manifest), "--split", args.split,
                "--sequence-start", "0", "--sequence-end", str(args.limit or 24415),
                "--output-dir", str(dest)]
    cmd = [sys.executable, "-m", "tala.cli.evaluate_tasks", *device, "--suite", args.suite,
           "--shots", str(args.shots), "--batch-size", str(args.batch_size), "--output", str(dest)]
    if args.include_path:
        cmd.extend(["--include-path", str(args.include_path)])
    if args.limit:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def run(args):
    if args.shots and args.suite != "commonsense9":
        raise ValueError("--shots applies only to Commonsense9")
    if (args.limit is not None and args.limit <= 0) or args.batch_size < 1:
        raise ValueError("use positive counts")
    if args.suite == "dev100m" and args.limit and args.limit > 24415:
        raise ValueError("DEV100M has 24415 rows")
    rows = pair(args.suite, args.models)
    plan = dict(suite=args.suite, shots=args.shots, limit=args.limit,
                mode="smoke" if args.limit else "full", device=args.device,
                metric="NLL (nats)" if args.suite == "dev100m" else "mean task score (%)",
                requirements={"dev100m": "matching held-out packed manifest, 24415 rows at 4096",
                              "commonsense9": "lm_eval 0.4.13, matching public dataset revisions",
                              "ruler6": "lm_eval 0.4.13, audited 4K YAML and prompts",
                              "ruler13": "lm_eval 0.4.13, audited 4K YAML and prompts"}[args.suite],
                checkpoints=[dict(id=r["id"], refs=r["paper_refs"], revision=r["revision"],
                                  repo=r["repo_id"], subfolder=r["subfolder"], config=r["config_path"],
                                  weight_sha256=next(f["sha256"] for f in r["files"] if f["path"] == "model.safetensors"),
                                  bytes=sum(f["bytes"] for f in r["files"])) for r in rows])
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    if not args.output:
        raise ValueError("--execute requires --output NEW_DIRECTORY")
    if args.output.exists():
        raise FileExistsError("use a new results directory")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("use a BF16 CUDA device or --device cpu")
    if args.suite == "dev100m":
        from ..data.packed import ShuffledPackedTokenStream
        if not args.data_manifest:
            raise ValueError("supply the matching --data-manifest")
        stream = ShuffledPackedTokenStream(args.data_manifest, args.split)
        if len(stream) < (args.limit or 24415) or stream.context != 4096:
            raise ValueError("DEV100M needs sufficient packed rows at context 4096")
        plan.update(data_manifest_sha256=hub.sha256(args.data_manifest), split=args.split)
    else:
        if args.suite.startswith("ruler"):
            if not args.include_path or not args.include_path.is_dir():
                raise ValueError("supply --include-path with trusted 4K task definitions")
            files = {str(f.relative_to(args.include_path)): hub.sha256(f)
                     for f in sorted(args.include_path.rglob("*")) if f.suffix in (".yaml", ".yml", ".py")}
            if not any(k.endswith((".yaml", ".yml")) for k in files):
                raise ValueError("no RULER YAMLs found")
            plan["task_files_sha256"] = files
        if importlib.metadata.version("lm_eval") != "0.4.13":
            raise ValueError("install the evaluation extra with lm_eval 0.4.13")
    if args.sources:
        for r, root in zip(rows, args.sources):
            hub.verify(r, root, core_only=True)
    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    values = []
    for i, row in enumerate(rows):
        source = args.sources[i] if args.sources else hub.fetch(row, offline=args.offline)
        dev = args.suite == "dev100m"
        dest = args.output / (row["id"] if dev else row["id"] + ".json")
        cmd = command(args, source, dest)
        (args.output / (row["id"] + ".args.json")).write_text(json.dumps(cmd, indent=2) + "\n")
        subprocess.run(cmd, check=True)
        path = dest / "summary.json" if dev else dest
        value, counts = metric(args.suite, json.loads(path.read_text()), bool(args.limit))
        expected = None
        if not args.limit:
            if dev:
                expected = row["paper_nll"]
            elif args.suite == "ruler13":
                expected = row["paper_sft_ruler13"]
        values.append(dict(model=row["id"], measured=value, counts=counts,
                           reference=expected, difference=None if expected is None else value - expected))
    if values[0]["counts"] != values[1]["counts"]:
        raise ValueError("different sample counts. Inspect each model output before comparing.")
    report = dict(suite=args.suite, mode=plan["mode"], metric=plan["metric"], results=values,
                  first_minus_second=values[0]["measured"] - values[1]["measured"])
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "comparison.json").write_text(text + "\n")
    with (args.output / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["suite", "mode", "metric", "model", "measured", "reference", "difference"])
        for r in values:
            writer.writerow([args.suite, plan["mode"], plan["metric"], r["model"], r["measured"],
                             r["reference"], r["difference"]])
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--models", nargs=2, metavar=("MODEL", "BASELINE"))
    p.add_argument("--sources", nargs=2, type=Path, help="existing bundle paths in model order")
    p.add_argument("--offline", action="store_true", help="use cached weights. Evaluation data must be provisioned separately")
    p.add_argument("--limit", type=int, help="smoke test only, examples per task or packed DEV rows")
    p.add_argument("--shots", type=int, default=0, choices=(0, 1, 5))
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--backend", choices=["reference", "sdpa", "flex"], default="reference")
    p.add_argument("--include-path", type=Path)
    p.add_argument("--data-manifest", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--execute", action="store_true", help="default is a download-free plan")
    p.add_argument("--output", type=Path)
    try:
        run(p.parse_args())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
