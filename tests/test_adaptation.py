"""End-to-end checks that need neither a Hub account nor a GPU."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tala import hub
from tala.adaptation import read_examples, windows, score, train, _entry
from tala.cli.paper import pair, metric
from tala.evaluation.tasks import TASK_SPECS, RULER13
from tala.recipes import audit
from tala.release import load_pretrained, generate_reference
from tala.training.runtime import build_training_model, load_model_config

save_file = pytest.importorskip("safetensors.torch").save_file
BASE = Path(__file__).resolve().parents[1]
DATA = [([1, 7, 2, 3, 12, 0, 2, 6, 2], 1)]


@pytest.fixture()
def source(tmp_path):
    path = tmp_path / "base"
    path.mkdir()
    cfg = path / "resolved_config.json"
    cfg.write_bytes((BASE / "configs/examples/tiny_tala.json").read_bytes())
    model = build_training_model(*load_model_config(json.loads(cfg.read_text()), backend="reference"))
    weights = path / "model.safetensors"
    save_file(model.state_dict(), str(weights))
    manifest = dict(paper="arXiv:2611.39694v2", config_file=cfg.name, weight_dtype="float32",
                    unique_parameters=sum(p.numel() for p in model.parameters()),
                    physical_layers=2, recursions=4, context_length=64,
                    files=[_entry(weights), _entry(cfg)])
    (path / "release_manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("scope", ["all", "norms"])
def test_train_reload_resume_and_score(tmp_path, source, scope):
    out = tmp_path / "trained"
    options = dict(length=4, lr=1e-3, offline=True, scope=scope)
    before = score(source, DATA, length=4, offline=True)
    result = train(source, DATA, out, steps=2, save_every=1, **options)
    resumed = train(tmp_path / "trained-step-1", DATA, tmp_path / "resumed",
                    resume=True, steps=1, **options)
    assert result["weight_sha256"] != before["weight_sha256"]
    assert result["weight_sha256"] == resumed["weight_sha256"]
    assert result["updates"][-1] == resumed["updates"][-1]
    assert result["step"] == resumed["step"] == 2
    assert hub.sha256(source / "model.safetensors") == before["weight_sha256"]
    after = score(out, DATA, length=4, offline=True)
    assert after["targets"] == 8 and after["blocks"] == 2 and after["nll"] != before["nll"]
    assert generate_reference(load_pretrained(out), torch.tensor([1, 7]), max_new_tokens=2).shape == (2,)
    with pytest.raises(ValueError, match="same data"):
        train(out, [([2, 3], 1)], tmp_path / "bad", steps=1, resume=True, **options)
    with pytest.raises(FileExistsError):
        train(source, DATA, out, steps=1, **options)
    with pytest.raises(ValueError, match="no training_state"):
        train(source, DATA, tmp_path / "bad", steps=1, resume=True, **options)


def test_packing_and_prompt_mask(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text("[[1, 3, 4, 5], [6, 2]]")
    assert windows(read_examples(tokens=path, offline=True), 2, 7) == [
        ([1, 3, 4], 0), ([4, 5], 0), ([6, 2], 0)]
    examples = [([1, 2, 3, 4, 5, 6], 4)]
    chunks = windows(examples, 2, 7)
    assert [y for tokens, skip in chunks for y in tokens[1 + skip:]] == [5, 6]
    with pytest.raises(ValueError, match="offline"):
        read_examples(text=path, offline=True)
    for row in [[], [1], [2, True], [0, 7], [1, -1]]:
        with pytest.raises(ValueError):
            windows([(row, 1)], 4, 7)


def test_real_recipe_and_stage_resolution():
    report = audit(root=BASE)
    assert report["checked"] == 94
    assert sum(x["kind"].startswith("gate") for x in report["models"]) == 24
    assert [x["stage"] for x in pair("ruler13")] == ["sft", "sft"]
    assert [x["stage"] for x in pair("dev100m")] == ["base", "base"]
    with pytest.raises(ValueError, match="SFT"):
        pair("ruler13", ["tala-1.2b", "lt-mla-1.2b"])
    with pytest.raises(ValueError, match="distinct"):
        pair("commonsense9", ["tala", "tala_l18_20b"])


def test_suites_require_real_counts():
    results = {"results": {k: {TASK_SPECS[k].metric + ",none": .5} for k in RULER13},
               "n-samples": {k: {"effective": 1} for k in RULER13}}
    assert metric("ruler13", results, True)[0] == 50
    with pytest.raises(ValueError, match="population"):
        metric("ruler13", results, False)
    for k in RULER13:
        results["n-samples"][k]["effective"] = 500
    assert metric("ruler13", results, False)[0] == 50
    results["results"][RULER13[0]]["4096,none"] = float("nan")
    with pytest.raises(ValueError, match="invalid metric"):
        metric("ruler13", results, False)


def test_train_cli_initializes_weights_and_can_resume(tmp_path, source, monkeypatch):
    import subprocess
    import sys

    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    subprocess.run([sys.executable, str(BASE / "scripts/make_tiny_packed_data.py"),
                    "--output", str(tmp_path), "--sequences", "8"], check=True)
    cmd = [sys.executable, "-m", "tala.cli.train", "--cpu-reference", "--backend", "reference",
           "--config", str(BASE / "configs/examples/tiny_tala.json"),
           "--data-manifest", str(tmp_path / "dataset.json"), "--max-steps", "2",
           "--global-batch-size", "2", "--micro-batch-size", "2", "--save-every", "1"]
    import tala
    monkeypatch.setenv("PYTHONPATH", str(Path(tala.__file__).resolve().parents[1]))
    a, b = tmp_path / "first", tmp_path / "again"
    subprocess.run([*cmd, "--init-from", str(source), "--output-dir", str(a)], check=True, cwd=tmp_path)
    receipt = json.loads((a / "warm_start.json").read_text())
    assert receipt["initial_weight_sha256"] == hub.sha256(source / "model.safetensors")
    assert receipt["start_step"] == 0
    subprocess.run([*cmd, "--resume", str(a / "checkpoint-step-00000001.pt"),
                    "--output-dir", str(b)], check=True, cwd=tmp_path)
    x, y = [torch.load(path / "checkpoint-step-00000002.pt", weights_only=True)
            for path in (a, b)]
    assert x["data_cursor"] == y["data_cursor"]
    assert all(torch.equal(y["model"][k], t) for k, t in x["model"].items())


def test_short_alias_even_inside_checkout(tmp_path, monkeypatch):
    package = tmp_path / "tala"
    package.mkdir()
    (package / "__init__.py").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hub, "fetch", lambda row, offline: (row["id"], offline))
    assert hub.local_or_cached("tala", offline=True) == ("tala_l18_20b", True)
    (package / "model.safetensors").touch()
    assert hub.local_or_cached("tala", offline=True) == package.resolve()


def test_reject_wrong_architecture(source):
    import dataclasses
    from tala.training.runtime import warm_start
    config = load_pretrained(source).config
    with pytest.raises(ValueError, match="configuration differs"):
        warm_start(source, dataclasses.replace(config, context_length=128), "reference", "cpu")


def test_cpu_quickstart_local_replay_and_mismatch(source, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BASE))
    from examples import tala_cpu

    meta = json.loads((source / "release_manifest.json").read_text())
    row = dict(hub.resolve(tala_cpu.DEFAULT), parameters=meta["unique_parameters"],
               layers=2, recursions=4, expected_batch=None, expected_ids=None,
               verified_backend="absorbed",
               files=[_entry(source / name) for name in sorted(hub.CORE)])
    monkeypatch.setattr(hub, "resolve", lambda name: row)
    monkeypatch.setattr(hub, "fetch", lambda *a, **kw: pytest.fail("unexpected download"))
    monkeypatch.setattr(tala_cpu, "TRAIN", [([1, 2, 3], 1), ([3, 4, 5], 1)])
    monkeypatch.setattr(tala_cpu, "HELD_OUT", [([2, 6, 3, 1], 1)])
    monkeypatch.setattr(tala_cpu.tempfile, "tempdir", str(tmp_path))
    report = tala_cpu.run(source=source, offline=True)
    assert report["targets"] == 3 and report["step"] == 2
    assert report["passed"] and report["resume_matches"]
    assert report["resumed_sha256"] == report["uninterrupted_sha256"]
    assert report["weight_sha256"] != report["resumed_sha256"]
    assert not list(tmp_path.glob("tala-demo-*"))

    # A different bundle may give the same four tokens. Identity must fail first.
    row["files"] = [dict(f, sha256="0" * 64) if f["path"] == "model.safetensors" else f
                    for f in row["files"]]
    with pytest.raises(ValueError, match="SHA-256 mismatch for model.safetensors"):
        tala_cpu.run(source=source, offline=True)
