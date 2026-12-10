"""Evaluate an existing, locally audited RULER-13 task population."""

from __future__ import annotations

import math
from pathlib import Path

from .tasks import RULER13, RULER_GENERATION_CAPS, TASK_SPECS


def load_ruler13(task_manager, include_path: Path, *, smoke: bool):
    """Require explicit task YAMLs and check the official generation contract."""
    root = include_path.resolve()
    for task_name in RULER13:
        entry = task_manager.task_index.get(task_name)
        if entry is None or entry.yaml_path is None or not entry.yaml_path.resolve().is_relative_to(root):
            raise ValueError(f"RULER-13 requires a task YAML for {task_name} under --include-path")

    tasks = task_manager.load(list(RULER13))["tasks"]
    for name, task in tasks.items():
        if task.get_config("output_type") != "generate_until":
            raise ValueError(f"{name} must use greedy generation")
        options = task.get_config("generation_kwargs") or {}
        if (options.get("max_gen_toks") != RULER_GENERATION_CAPS[name]
                or options.get("do_sample") is not False or options.get("until") != []):
            raise ValueError(f"{name} must use its RULER generation cap, no sampling and no stop strings")
        if not smoke and len(task.test_docs()) != TASK_SPECS[name].expected_samples:
            raise ValueError(f"{name} must contain {TASK_SPECS[name].expected_samples} test documents")
    return list(tasks.values())


def summarize_ruler13(result: dict, *, smoke: bool) -> dict:
    """Summarize verified 4,096-token task metrics with equal task weights."""
    scores = {}
    counts = {}
    for name in RULER13:
        samples = result.get("n-samples", {}).get(name, {}).get("effective")
        if not isinstance(samples, int) or samples < 1:
            raise ValueError(f"{name} has no effective RULER samples")
        counts[name] = samples
        if not smoke and samples != TASK_SPECS[name].expected_samples:
            raise ValueError(f"{name} evaluated {samples} samples, expected {TASK_SPECS[name].expected_samples}")
        metric = result.get("results", {}).get(name, {}).get(f"{TASK_SPECS[name].metric},none")
        if not isinstance(metric, (int, float)) or not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError(f"{name} did not produce a valid 4,096-context RULER score")
        scores[name] = metric

    report = {"scope": "smoke" if smoke else "full", "counts": counts, "per_task": scores}
    if not smoke:
        report["macro_average"] = sum(scores.values()) / len(scores)
    return report
