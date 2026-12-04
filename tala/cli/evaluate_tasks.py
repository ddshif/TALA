"""Run the frozen Commonsense9 or RULER6 task contract."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from ..evaluation.lm_eval_adapter import build_lm_eval_adapter
from ..evaluation.tasks import COMMONSENSE9, RULER6, TASK_SPECS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="trusted training .pt file")
    source.add_argument("--release", type=Path, help="verified model-only bundle directory")
    parser.add_argument("--config", type=Path, help="required with --checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--suite", choices=("commonsense9", "ruler6", "all"), default="all")
    parser.add_argument("--task", action="append", choices=tuple(TASK_SPECS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backend", choices=("reference", "sdpa", "flex"), default="flex")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.config is not None) != (args.checkpoint is not None):
        parser.error("--config is required with --checkpoint and is built into --release")
    if args.device == "cpu" and args.backend == "flex":
        parser.error("--device cpu requires --backend reference or sdpa")
    try:
        from lm_eval import simple_evaluate
        from lm_eval.tasks import TaskManager
        from lm_eval.utils import handle_non_serializable
    except ImportError as error:
        raise RuntimeError("install the 'evaluation' extra") from error
    if importlib.metadata.version("lm_eval") != "0.4.13":
        raise RuntimeError("the frozen protocol requires lm_eval==0.4.13")
    if args.task:
        tasks = tuple(args.task)
    else:
        tasks = {
            "commonsense9": COMMONSENSE9,
            "ruler6": RULER6,
            "all": COMMONSENSE9 + RULER6,
        }[args.suite]
    if any(TASK_SPECS[task].family == "ruler" for task in tasks) and args.include_path is None:
        raise ValueError("RULER6 requires --include-path to the audited task YAML directory")
    raw = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    model = build_lm_eval_adapter(
        raw_config=raw, checkpoint=args.checkpoint, batch_size=args.batch_size,
        release=args.release, device=args.device, backend=args.backend,
    )
    manager_kwargs = {"metadata": {"tokenizer": "gpt2", "max_seq_lengths": [4096]}}
    if args.include_path is not None:
        manager_kwargs.update(include_path=str(args.include_path), include_defaults=True)
    result = simple_evaluate(
        model=model,
        model_args={"tokenizer": "gpt2"},
        task_manager=TaskManager(**manager_kwargs),
        tasks=list(tasks),
        num_fewshot=0,
        limit=args.limit,
        bootstrap_iters=10_000,
        log_samples=True,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        metadata={"tokenizer": "gpt2", "max_seq_lengths": [4096]},
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=handle_non_serializable) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
