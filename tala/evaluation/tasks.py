"""Frozen task names, metrics, and full-population sizes used in the paper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    family: str
    metric: str
    expected_samples: int


TASK_SPECS = {
    "lambada_openai": TaskSpec("commonsense", "acc", 5_153),
    "lambada_standard": TaskSpec("commonsense", "acc", 5_153),
    "hellaswag": TaskSpec("commonsense", "acc_norm", 10_042),
    "piqa": TaskSpec("commonsense", "acc_norm", 1_838),
    "winogrande": TaskSpec("commonsense", "acc", 1_267),
    "arc_easy": TaskSpec("commonsense", "acc_norm", 2_376),
    "arc_challenge": TaskSpec("commonsense", "acc_norm", 1_172),
    "sciq": TaskSpec("commonsense", "acc_norm", 1_000),
    "mmlu_continuation": TaskSpec("commonsense", "acc", 14_042),
    "niah_single_1": TaskSpec("ruler", "4096", 500),
    "niah_single_2": TaskSpec("ruler", "4096", 500),
    "niah_single_3": TaskSpec("ruler", "4096", 500),
    "niah_multikey_1": TaskSpec("ruler", "4096", 500),
    "niah_multivalue": TaskSpec("ruler", "4096", 500),
    "niah_multiquery": TaskSpec("ruler", "4096", 500),
    "niah_multikey_2": TaskSpec("ruler", "4096", 500),
    "niah_multikey_3": TaskSpec("ruler", "4096", 500),
    "ruler_vt": TaskSpec("ruler", "4096", 500),
    "ruler_cwe": TaskSpec("ruler", "4096", 500),
    "ruler_fwe": TaskSpec("ruler", "4096", 500),
    "ruler_qa_squad": TaskSpec("ruler", "4096", 500),
    "ruler_qa_hotpot": TaskSpec("ruler", "4096", 500),
}

COMMONSENSE9 = tuple(name for name, spec in TASK_SPECS.items() if spec.family == "commonsense")
RULER6 = (
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
    "niah_multivalue", "niah_multiquery",
)
RULER13 = tuple(name for name, spec in TASK_SPECS.items() if spec.family == "ruler")
RULER_GENERATION_CAPS = {
    **{name: 128 for name in RULER13 if name.startswith("niah_")},
    "ruler_vt": 30,
    "ruler_cwe": 120,
    "ruler_fwe": 50,
    "ruler_qa_squad": 32,
    "ruler_qa_hotpot": 32,
}
