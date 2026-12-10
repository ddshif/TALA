from pathlib import Path
from types import SimpleNamespace

import pytest

from tala.evaluation.ruler import load_ruler13, summarize_ruler13
from tala.evaluation.tasks import RULER6, RULER13


def test_ruler13_macro_requires_complete_task_populations():
    assert len(RULER13) == 13
    assert RULER13[:6] == RULER6
    result = {
        "results": {name: {"4096,none": index / 12} for index, name in enumerate(RULER13)},
        "n-samples": {name: {"effective": 500} for name in RULER13},
    }
    assert summarize_ruler13(result, smoke=False)["macro_average"] == pytest.approx(0.5)

    result["n-samples"][RULER13[0]]["effective"] = 10
    with pytest.raises(ValueError, match="evaluated 10 samples"):
        summarize_ruler13(result, smoke=False)
    assert "macro_average" not in summarize_ruler13(result, smoke=True)

    result["results"][RULER13[-1]]["4096,none"] = -1
    with pytest.raises(ValueError, match="valid 4,096-context RULER score"):
        summarize_ruler13(result, smoke=True)


def test_ruler13_rejects_an_unoverridden_upstream_task(tmp_path):
    task_dir = tmp_path / "audited"
    index = {name: SimpleNamespace(yaml_path=task_dir / f"{name}.yaml") for name in RULER13}
    task = RULER13[-1]
    index[task].yaml_path = Path("built-in") / f"{task}.yaml"
    manager = SimpleNamespace(task_index=index)

    with pytest.raises(ValueError, match=task):
        load_ruler13(manager, task_dir, smoke=False)
