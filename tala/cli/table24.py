"""Paired Table 24 protocol. Print a plan unless explicitly asked to run CUDA."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

from .. import hub
from ..validation import PAPER_V2_T24

BUDGET = 70 * 2**30
PHASES = ("prefill", "capture", "decode")
PAIR = ("tala_l18_20b", "lt_mla_l18_20b")


def dump(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_digest():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(hub.sha256(path)))
    return digest.hexdigest()


def cohorts(rows, batch):
    """Prefer disjoint rows even for shorter prefixes of the batch sweep."""
    if (rows.ndim != 2 or rows.shape[1] != 4096 or rows.dtype.kind not in "ui"
            or batch < 1 or len(rows) < 3 * batch):
        raise ValueError("need 3 × the largest batch in real 4096-token rows")
    data = rows[:3 * batch]
    if data.min() < 0 or data.max() >= 50257:
        raise ValueError("expected GPT-2 token IDs")
    data = data.astype(np.int32, copy=False)
    if len({hashlib.sha256(row.tobytes()).digest() for row in data}) != len(data):
        raise ValueError("duplicate request rows in the three cohorts")
    return data.reshape(3, batch, 4096)


def inputs(path, batch):
    if path.suffix == ".npy":
        return cohorts(np.load(path, allow_pickle=False, mmap_mode="r"), batch), "caller-supplied GPT-2 IDs"
    import tiktoken
    ids = tiktoken.get_encoding("gpt2").encode_ordinary(path.read_text(encoding="utf-8"))
    limit = 3 * batch * 4096
    if len(ids) < limit:
        raise ValueError(f"need at least {limit} tokens from independent text, got {len(ids)}")
    data = np.array(ids[:limit], dtype=np.int32).reshape(-1, 4096)
    return cohorts(data, batch), "GPT-2 / tiktoken " + metadata.version("tiktoken")


def inspect_measurement(raw, batch, backend, repeats):
    if not raw["graph_check"]["passed"] or raw["batch"] != batch or raw["context"] != 4096:
        raise ValueError("missing correctness check or wrong shape")
    rows = raw["repeats"]
    if len(rows) != repeats or raw["timing_mode"] != "graph" or raw["backend"] != backend:
        raise ValueError("unexpected benchmark protocol")
    out = []
    for r in rows:
        if (r["effective_backend"] != backend or r["timing_mode"] != "graph"
                or r["decode_steps"] != 128 or r["prefill_tokens"] != batch * 3968):
            raise ValueError("incorrect token count or backend mismatch")
        seconds = r["decode_wall_seconds"]
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid timing")
        peaks = {phase: r[phase + "_memory"]["conservative_device_peak"] for phase in PHASES}
        if not all(isinstance(n, int) and n > 0 for n in peaks.values()):
            raise ValueError("incomplete device memory sample")
        out.append(dict(ms=seconds * 1000 / 128, tokens_s=batch * 128 / seconds,
                        status="pass" if max(peaks.values()) <= BUDGET else "over_budget",
                        peak_bytes=peaks, kv_bytes=r["physical_cache_bytes"],
                        backend=r["effective_backend"], seconds=seconds))
    return out


def summarize(trials):
    """Discard an entire point if a cohort or trial fails."""
    points = defaultdict(list)
    for r in trials:
        points[(r["id"], r["batch"])].append(r)
    table = []
    for (name, batch), rows in sorted(points.items()):
        groups = [[r for r in rows if r["cohort"] == c] for c in range(3)]
        count = 2 if batch == 1 else 3
        if (any(r["status"] != "pass" for r in rows)
                or any(len(g) != count or {r["trial"] for r in g} != set(range(count)) for g in groups)):
            continue
        point = dict(id=name, batch=batch,
                     max_device_bytes=max(max(r["peak_bytes"].values()) for r in rows),
                     max_cache_bytes=max(r["kv_bytes"] for r in rows))
        for metric in ("ms", "tokens_s"):
            values = [statistics.median(r[metric] for r in g) for g in groups]
            point[metric] = statistics.median(values)
            point[metric + "_by_cohort"] = values
        if batch == 1:
            point["paper_ms"] = PAPER_V2_T24[name]["decode_ms"]
            point["delta_ms_pct"] = (point["ms"] / point["paper_ms"] - 1) * 100
        table.append(point)
    peaks = {}
    for name in sorted({p["id"] for p in table}):
        subset = [p for p in table if p["id"] == name]
        best = max(subset, key=lambda p: p["tokens_s"])
        peaks[name] = dict(largest_passing_batch=max(p["batch"] for p in subset),
                           best_batch=best["batch"], best_tokens_s=best["tokens_s"])
    return dict(points=table, observed_on_grid=peaks, paper_reference=PAPER_V2_T24)


def persist(root, records):
    dump(root / "trials.json", records)
    result = summarize(records)
    dump(root / "summary.json", result)
    for stem, report in (("trials", records), ("summary", result["points"])):
        with (root / (stem + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            fields = sorted(set().union(*(row.keys() for row in report)))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in report:
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})


def launch(root, model, source, backend, data, batch, c, run, timeout, code):
    """Each worker owns a fresh CUDA context. No retries with a different backend."""
    slug = f"{model['id']}-b{batch}-c{c}-w{run}"
    request = root / f"b{batch}-c{c}.npy"
    if not request.exists():
        np.save(request, data[c, :batch], allow_pickle=False)
    target = root / (slug + ".json")
    repeats = 1 if batch == 1 else 3
    args = [sys.executable, "-m", "tala.cli.benchmark_inference", str(source),
            "--tokens", str(request), "--backend", backend, "--steps", "128", "--mode", "graph",
            "--check-graph", "--repeats", str(repeats), "--output", str(target),
            "--prefill-ffn-tile", "1024", "--prefill-request-chunk", "4"]
    if batch == 1:
        args.append("--paper-single")
    info = dict(id=model["id"], revision=model["revision"], batch=batch, cohort=c,
                requested_backend=backend, source_sha256=code, request_sha256=hub.sha256(request),
                weight_sha256=next(i["sha256"] for i in model["files"] if i["path"] == "model.safetensors"),
                raw=target.name)
    log = root / (slug + ".log")
    try:
        with log.open("w") as stream:
            subprocess.run(args, timeout=timeout, check=True, stderr=subprocess.STDOUT, stdout=stream)
        raw = json.loads(target.read_text())
        rows = inspect_measurement(raw, batch, backend, repeats)
        return [dict(**info, trial=run + i, gpu=raw["gpu"], torch=raw["torch"], cuda=raw["cuda"],
                     **row) for i, row in enumerate(rows)]
    except subprocess.TimeoutExpired:
        status = "timeout"
    except subprocess.CalledProcessError:
        status = "oom" if "out of memory" in log.read_text(errors="replace").lower() else "worker_failed"
    except (KeyError, TypeError, ValueError, OSError):
        status = "invalid_measurement"
    return [dict(**info, trial=run, status=status, log=log.name)]


def versions():
    result = {}
    for name in ("torch", "numpy", "triton", "flash-attn", "nvidia-ml-py", "tiktoken"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    try:
        result["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            timeout=10, text=True).splitlines()
    except (OSError, subprocess.SubprocessError):
        result["driver"] = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="authorized UTF-8 text or 2D GPT-2 .npy")
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--backend", default="bmm_tensor_core")
    parser.add_argument("--output", type=Path, help="a new local directory for trials and token rows")
    parser.add_argument("--timeout", type=int, default=900, help="per child in seconds")
    parser.add_argument("--exclusive", action="store_true", help="record that the GPU is dedicated")
    parser.add_argument("--execute", action="store_true", help="start GPU workers on the current host")
    args = parser.parse_args()
    grid = sorted(set(args.batches))
    if grid[0] <= 0 or args.timeout <= 0:
        parser.error("use positive batch sizes and timeout")
    pair = [hub.resolve(k) for k in PAIR]
    code = source_digest()
    plan = dict(protocol="paired forced decode on independent text", models=PAIR, batches=grid,
                backend=args.backend, source_sha256=code, budget_bytes=BUDGET, exclusive=args.exclusive,
                prompt=3968, steps=128, cohorts=3, rows_required=3 * max(grid), trials_per_cohort_B1=2,
                trials_per_cohort_other=3, timeout_seconds=args.timeout,
                workers=len(pair) * 3 * sum(2 if b == 1 else 1 for b in grid))
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return
    if args.input is None or args.output is None:
        parser.error("execution requires --input and a new --output directory")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("select one BF16 CUDA device")
    if torch.cuda.device_count() != 1:
        parser.error("make one GPU visible to ensure consistent memory accounting")
    try:
        sources = {r["id"]: hub.fetch(r, offline=True) for r in pair}
        data, tokenizer = inputs(args.input, max(grid))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "protocol.json", dict(**plan, tokenizer=tokenizer, versions=versions(),
                                     input_sha256=hub.sha256(args.input), order="contiguous, offset zero"))
    records = []
    for batch in grid:
        for c in range(3):
            for run in range(2 if batch == 1 else 1):
                for model in (pair if (c + run) % 2 == 0 else pair[::-1]):
                    records.extend(launch(root, model, sources[model["id"]], args.backend, data,
                                          batch, c, run, args.timeout, code))
                    persist(root, records)
    if any(row["status"] != "pass" for row in records):
        raise SystemExit("some points were excluded, inspect trials.csv")


if __name__ == "__main__":
    main()
