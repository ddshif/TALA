"""Run Commonsense9 or audited RULER tasks with lm-eval."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from ..evaluation.fewshot import lambada_validation_demos
from ..evaluation.lm_eval_adapter import build_lm_eval_adapter
from ..evaluation.ruler import load_ruler13, summarize_ruler13
from ..evaluation.tasks import COMMONSENSE9, RULER6, RULER13, TASK_SPECS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="trusted training .pt file")
    source.add_argument("--release", type=Path, help="verified model-only bundle directory")
    parser.add_argument("--config", type=Path, help="required with --checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--suite", choices=("commonsense9", "ruler6", "ruler13", "all"), default="all")
    parser.add_argument("--task", action="append", choices=tuple(TASK_SPECS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backend", choices=("reference", "sdpa", "flex"), default="flex")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shots", type=int, choices=(0, 1, 5), default=0)
    parser.add_argument("--aggregate-only", action="store_true")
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
            "ruler13": RULER13,
            "all": COMMONSENSE9 + RULER6,
        }[args.suite]
    if any(TASK_SPECS[task].family == "ruler" for task in tasks) and args.include_path is None:
        raise ValueError("RULER requires --include-path to the audited task YAML directory")
    if args.shots and any(TASK_SPECS[task].family != "commonsense" for task in tasks):
        parser.error("--shots applies to commonsense tasks")
    manager_kwargs = {"metadata": {"tokenizer": "gpt2", "max_seq_lengths": [4096]}}
    if args.include_path is not None:
        manager_kwargs.update(include_path=str(args.include_path), include_defaults=True)
    manager = TaskManager(**manager_kwargs)
    selected_tasks = list(tasks)
    ruler13 = len(tasks) == len(RULER13) and set(tasks) == set(RULER13)
    if ruler13:
        selected_tasks = load_ruler13(manager, args.include_path, smoke=args.limit is not None)
    if args.shots and "lambada_openai" in tasks:
        from datasets import load_dataset

        task = manager.load(["lambada_openai"])["tasks"]["lambada_openai"]
        validation = load_dataset("cimec/lambada", "plain_text", split="validation")
        pool = lambada_validation_demos(validation, task.test_docs())
        if len(pool) <= args.shots:
            raise RuntimeError("insufficient disjoint LAMBADA validation demonstrations")
        task.sampler.df = pool
        selected_tasks[tasks.index("lambada_openai")] = task
    raw = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    model = build_lm_eval_adapter(
        raw_config=raw, checkpoint=args.checkpoint, batch_size=args.batch_size,
        release=args.release, device=args.device, backend=args.backend,
    )
    result = simple_evaluate(
        model=model,
        model_args={"tokenizer": "gpt2"},
        task_manager=manager,
        tasks=selected_tasks,
        num_fewshot=args.shots,
        limit=args.limit,
        bootstrap_iters=10_000,
        log_samples=not args.aggregate_only,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        metadata={"tokenizer": "gpt2", "max_seq_lengths": [4096]},
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=42 if args.shots else 1234,
    )
    if args.shots:
        result["tala_fewshot"] = {"shots": args.shots, "seed": 42}
        if "lambada_openai" in tasks:
            result["tala_fewshot"]["lambada_openai"] = "cross-variant validation demonstrations"
        if set(tasks) == set(COMMONSENSE9) and args.limit is None:
            metrics = [result["results"][task][f"{TASK_SPECS[task].metric},none"] for task in tasks]
            result["tala_fewshot"]["commonsense9_mean"] = sum(metrics) / len(metrics)
    if ruler13:
        result["tala_ruler13"] = summarize_ruler13(result, smoke=args.limit is not None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=handle_non_serializable) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
