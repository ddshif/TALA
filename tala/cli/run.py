"""Score fixed examples or continue next-token training from a public ID or local bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..adaptation import read_examples, score, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("score", "train"):
        sub = commands.add_parser(name)
        sub.add_argument("source", help="model ID, alias or directory with the three model files")
        dataset = sub.add_mutually_exclusive_group(required=True)
        dataset.add_argument("--ids", type=int, nargs="+", help="one row of token IDs")
        dataset.add_argument("--tokens", type=Path, help="JSON array of IDs or array of independent rows")
        dataset.add_argument("--text", type=Path, help="one UTF-8 document, tokenized with GPT-2")
        dataset.add_argument("--jsonl", type=Path, help="one prompt/completion object per line")
        sub.add_argument("--block-size", type=int, default=128)
        sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        sub.add_argument("--offline", action="store_true", help="local files or managed cache, ID inputs only")
        sub.add_argument("--output", type=Path, required=name == "train",
                         help="new JSON file for scores or new directory for training")
        if name == "score":
            sub.add_argument("--compare", help="second ID or local directory for the same examples")
        else:
            sub.add_argument("--steps", type=int, required=True, help="additional optimizer updates")
            sub.add_argument("--save-every", type=int, default=0, help="also save intermediate sibling directories")
            sub.add_argument("--lr", type=float, default=1e-5)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--scope", choices=["all", "norms"], default="all")
            sub.add_argument("--resume", action="store_true", help="restore optimizer and cursor of a trusted local run")
    args = parser.parse_args()
    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"choose an unused output path: {args.output}")
        examples = read_examples(ids=args.ids, tokens=args.tokens, text=args.text,
                                 jsonl=args.jsonl, offline=args.offline)
        opts = dict(device=args.device, offline=args.offline, length=args.block_size)
        if args.action == "train":
            results = train(args.source, examples, args.output, steps=args.steps, scope=args.scope,
                            seed=args.seed, lr=args.lr, resume=args.resume, save_every=args.save_every, **opts)
        else:
            results = {"model": score(args.source, examples, **opts)}
            if args.compare:
                ref = score(args.compare, examples, **opts)
                results.update(baseline=ref, nll_difference=results["model"]["nll"] - ref["nll"])
        report = json.dumps(results, indent=2, allow_nan=False)
        if args.action == "score" and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(report + "\n")
        print(report)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
