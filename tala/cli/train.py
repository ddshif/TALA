"""CLI for formal configuration dry-runs and production training."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

# torchrun starts one Python process per rank.  A shared Triton/Inductor cache is
# unsafe when many ranks compile the same FlexAttention graph concurrently: one
# process can observe another process's partially written metadata or cubin.
# Give every rank a local cache before importing the model/runtime modules.
if "LOCAL_RANK" in os.environ:
    _cache_key = f"tala-{socket.gethostname()}-rank{os.environ['LOCAL_RANK']}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/{_cache_key}/inductor"
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/{_cache_key}/triton"

from ..training.runtime import dry_run, train


def _expand(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/tala"))
    parser.add_argument("--backend", choices=("reference", "sdpa", "flex"), default="flex")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialization-artifact-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dry_run:
        result = dry_run(
            raw,
            backend=args.backend,
            initialization_artifact_root=args.initialization_artifact_root,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    data_manifest = args.data_manifest
    if data_manifest is None:
        configured = raw.get("dataset", {}).get("path") or raw.get("science", {}).get("dataset_manifest")
        if not configured:
            raise ValueError("--data-manifest is required when the config has no dataset path")
        data_manifest = _expand(str(configured))
    train(
        raw=raw,
        data_manifest=data_manifest.resolve(),
        output_dir=args.output_dir.resolve(),
        backend=args.backend,
        max_steps=args.max_steps,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        save_every=args.save_every,
        log_every=args.log_every,
        resume=args.resume.resolve() if args.resume else None,
        initialization_artifact_root=(args.initialization_artifact_root.resolve() if args.initialization_artifact_root else None),
    )


if __name__ == "__main__":
    main()
