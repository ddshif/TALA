"""Find, restore or compare native TALA research models."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from .. import hub

PAIRS = {"table24": ("tala", "lt-mla"), "nonloop": ("nonloop", "mla-nonloop")}


def select(args):
    rows = hub.catalog()
    if args.action == "list":
        return [r for r in rows if (args.all or r["status"] == "released")
                and (not args.family or r["family"] == args.family)
                and (not args.ref or args.ref.upper() in [s.upper() for s in r["paper_refs"]])
                and (args.kv is None or r["kv_bytes"] == args.kv)
                and (not args.stage or r["stage"] == args.stage)]
    if args.name == "all":
        return [r for r in rows if r["status"] == "released"]
    if args.name in PAIRS:
        return [hub.resolve(k) for k in PAIRS[args.name]]
    if args.name in {r["family"] for r in rows}:
        selected = {}
        for r in rows:
            if r["family"] == args.name:
                target = hub.resolve(r["id"]) if r.get("same_checkpoint_as") else r
                if target["status"] == "released":
                    selected[target["id"]] = target
        return list(selected.values())
    return [hub.resolve(args.name)]


def show(rows):
    print("ID                              FAMILY           STAGE          KV B/t    STATUS      V2")
    for r in rows:
        kv = str(int(r['kv_bytes'])) if r['kv_bytes'] is not None else '-'
        label = r['status']
        if r.get("same_checkpoint_as"):
            label = "see " + r["same_checkpoint_as"]
        print(f"{r['id']:<31} {r['family']:<16} {r['stage']:<13} {kv:>7}    "
              f"{label:<11} {', '.join(r['paper_refs'])}")


def report(checks, output):
    text = json.dumps(checks, indent=2, allow_nan=False)
    print(text)
    if not output:
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(text + "\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "revision", "weight_sha256", "parameters", "logical_bf16_kv_bytes_per_token",
                         "cpu_fp32_cache_bytes", "max_abs_error", "passed", "first_greedy_ids", "paper_decode_ms"])
        for row in checks:
            c = row["cpu_fp32"]
            writer.writerow([row["id"], row["model_revision"], row["weight_sha256"], row["parameters"],
                             row["logical_bf16_kv_bytes_per_token"], c["cache_allocated_bytes"],
                             c["max_abs_error"], c["passed"], json.dumps(c["greedy_ids"][0]),
                             (row["paper_v2_table24"] or {}).get("decode_ms")])


def run(args):
    if args.action == "recipes":
        from ..recipes import audit
        print(json.dumps(audit(args.name, args.root), indent=2))
        return
    if args.action == "path":
        print(hub.fetch(hub.resolve(args.name), args.cache, offline=args.offline))
        return
    if args.action == "tiny":
        from ..validation import tiny_model, compare_prefixes
        print(json.dumps(compare_prefixes(tiny_model()), indent=2))
        return
    if args.action == "list":
        rows = select(args)
        print(json.dumps(rows, indent=2)) if args.json else show(rows)
        return
    if args.action in {"check", "compare"}:
        from ..validation import check_model
        names = [args.name] if args.action == "check" else PAIRS[args.name]
        entries = [hub.resolve(name) for name in names]
        paths = [args.source, getattr(args, "baseline", None)]
        for i, entry in enumerate(entries):
            if not paths[i]:
                hub.validate(entry)
        results = []
        for i, entry in enumerate(entries):
            root = paths[i] or hub.fetch(entry, args.cache, offline=args.offline)
            results.append(check_model(entry, root))
        report(results, args.output)
        return
    rows = select(args)
    if not rows:
        raise ValueError("no downloadable models in that family")
    plans = [hub.plan(r, args.cache) for r in rows]
    print(json.dumps(dict(models=plans, total_missing_bytes=sum(p["missing_bytes"] for p in plans)), indent=2))
    if args.action == "fetch" and not args.download:
        print("Plan only. Add --download to transfer these files.", file=sys.stderr)
        return
    failures = []
    for row in rows:
        try:
            root = hub.fetch(row, args.cache, offline=args.action == "verify")
            print(f"Verified {row['id']} at {root}", file=sys.stderr)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(str(exc))
    if failures:
        raise RuntimeError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("tiny", help="synthetic offline CPU check")
    recipes = actions.add_parser("recipes", help="audit local configs and model sizes without downloading weights")
    recipes.add_argument("name", nargs="?", default="all")
    recipes.add_argument("--root", type=Path, default=Path("."))
    path = actions.add_parser("path", help="verify or download one checkpoint and print its local directory")
    path.add_argument("name", help="public model ID or alias")
    path.add_argument("--cache", type=Path)
    path.add_argument("--offline", action="store_true")
    listing = actions.add_parser("list", help="browse released models and paper recipes")
    listing.add_argument("--all", action="store_true", help="also show recipes without weights")
    listing.add_argument("--family")
    listing.add_argument("--stage")
    listing.add_argument("--ref", help="v2 table or figure, e.g. T24")
    listing.add_argument("--kv", type=int, help="logical BF16 bytes per token")
    listing.add_argument("--json", action="store_true")
    for action in ("fetch", "verify", "check", "compare"):
        sub = actions.add_parser(action)
        sub.add_argument("--cache", type=Path, help="managed cache, defaults to TALA_HOME or ~/.cache/tala")
        if action == "compare":
            sub.add_argument("name", choices=PAIRS, nargs="?", default="table24")
            sub.add_argument("--baseline", type=Path, help="local baseline bundle")
        else:
            sub.add_argument("name", help="model ID or alias" if action == "check" else "ID, alias, pair, family or all")
        if action in ("check", "compare"):
            sub.add_argument("--offline", action="store_true")
            sub.add_argument("--source", type=Path, help="local model bundle")
            sub.add_argument("--output", type=Path, help="new output directory for JSON and CSV")
        if action == "fetch":
            sub.add_argument("--download", action="store_true", help="perform the plan")
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
