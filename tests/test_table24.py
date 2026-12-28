import json
import numpy as np
import pytest

from tala.cli import table24 as sweep
from tala.inference_benchmark import check_repeats


def test_trials_require_explicit_mode():
    check_repeats((1, 4096), 128, "graph", 2, True)
    check_repeats((1, 4096), 128, "graph", 1, True)
    check_repeats((2, 16), 8, "eager", 3, False)
    for shape, steps, mode, repeat, paper in [
            ((1, 4096), 128, "graph", 2, False), ((2, 4096), 128, "graph", 2, True),
            ((1, 4096), 128, "eager", 1, True), ((1, 1024), 128, "graph", 2, True),
            ((1, 4096), 32, "graph", 2, True)]:
        with pytest.raises(ValueError):
            check_repeats(shape, steps, mode, repeat, paper)


def test_cohorts_are_disjoint():
    rows = np.arange(6 * 4096).reshape(6, 4096)
    data = sweep.cohorts(rows, 2)
    assert data.shape == (3, 2, 4096)
    assert np.array_equal(data[1, 0], rows[2])
    for value in (rows[:5], rows[:, :4095], rows.astype(float), rows + 50000, rows * 0):
        with pytest.raises(ValueError):
            sweep.cohorts(value, 2)


def fake_run(batch=1):
    row = dict(decode_steps=128, prefill_tokens=batch * 3968, effective_backend="example",
               decode_wall_seconds=1.28, timing_mode="graph", physical_cache_bytes=100)
    for phase in sweep.PHASES:
        row[phase + "_memory"] = dict(conservative_device_peak=sweep.BUDGET)
    return dict(graph_check={"passed": True}, context=4096, batch=batch, backend="example",
                repeats=[row], timing_mode="graph", gpu="example", torch="example", cuda="example")


@pytest.mark.parametrize("phase", sweep.PHASES)
def test_exclude_peak_in_any_phase(phase):
    raw = fake_run()
    measured, = sweep.inspect_measurement(raw, 1, "example", 1)
    assert (measured["status"], measured["ms"], measured["tokens_s"]) == ("pass", 10, 100)
    raw["repeats"][0][phase + "_memory"]["conservative_device_peak"] += 1
    assert sweep.inspect_measurement(raw, 1, "example", 1)[0]["status"] == "over_budget"
    raw["repeats"][0]["effective_backend"] = "unexpected"
    with pytest.raises(ValueError):
        sweep.inspect_measurement(raw, 1, "example", 1)


def test_exclude_incomplete_and_separate_best_batch(tmp_path):
    trials = []
    for b, speed in ((1, 100), (4, 300), (8, 200)):
        for c in range(3):
            for r in range(2 if b == 1 else 3):
                trials.append(dict(id=sweep.PAIR[0], batch=b, cohort=c, trial=r, kv_bytes=b,
                                   peak_bytes={"prefill": 42}, ms=10 + c + r,
                                   tokens_s=speed + c + r, status="pass"))
    sweep.persist(tmp_path, trials)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["points"][0]["ms"] == 11.5
    assert summary["observed_on_grid"][sweep.PAIR[0]] == dict(
        largest_passing_batch=8, best_batch=4, best_tokens_s=302)
    trials[0]["status"] = "timeout"
    assert [p["batch"] for p in sweep.summarize(trials[:-1])["points"]] == [4]


def test_launch_data_and_failure(monkeypatch, tmp_path):
    data = np.arange(3 * 4096).reshape(3, 1, 4096)
    args = (tmp_path, sweep.hub.resolve("tala"), tmp_path, "example", data, 1, 0, 0, 40, "code")

    def mock_worker(cmd, **kw):
        assert "--paper-single" in cmd and kw["timeout"] == 40
        path = sweep.Path(cmd[cmd.index("--output") + 1])
        path.write_text(json.dumps(fake_run()))

    monkeypatch.setattr(sweep.subprocess, "run", mock_worker)
    assert sweep.launch(*args)[0]["status"] == "pass"

    def timeout(cmd, **kw):
        raise sweep.subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(sweep.subprocess, "run", timeout)
    assert sweep.launch(*args)[0]["status"] == "timeout"
