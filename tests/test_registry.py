"""Offline release regressions. No Hub credentials, large files or GPU required."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tala import hub
from tala.accounting.resources import logical_kv_bytes
from tala.cli import models
from tala.release import generate_reference, load_pretrained
from tala.training.runtime import train
from tala.validation import compare_prefixes, tiny_model

PROJECT = Path(__file__).resolve().parents[1]


def test_paper_index():
    rows = hub.catalog()
    assert all(r["family"] != "scaling" for r in rows)
    for r in rows:
        if r["config_path"]:
            assert hub.sha256(PROJECT / r["config_path"]) == r["config_digest"]
        if r.get("same_checkpoint_as"):
            assert hub.resolve(r["same_checkpoint_as"])["id"] != r["id"]
        if r["stage"] == "sft":
            assert hub.resolve(r["parent"])["stage"] == "base"
            assert r["recipe_step"] == 763
    assert hub.resolve("lt-mla")["kv_bytes"] == 27648
    assert hub.resolve("TALA")["kv_bytes"] == 27904
    assert hub.resolve("nonloop")["kv_bytes"] == hub.resolve("mla-nonloop")["kv_bytes"] == 10656
    assert len([r for r in rows if "T24" in r["paper_refs"]]) == 5
    assert hub.resolve("b500_soft_budget")["status"] == "unassigned"


def test_diagnostic_recipe_metadata():
    for key in ("b150_no_pressure", "b150_soft_budget", "b500_soft_budget"):
        row = hub.resolve(key)
        cfg = json.loads((PROJECT / row["config_path"]).read_text())
        training = cfg["training"]
        assert row["parameters"] == cfg["resources"]["parameter_count"]
        assert row["recipe_step"] == training["updates"]
        expected = training["updates"] * training["global_batch_sequences"] * cfg["model"]["context_length"]
        if expected != training["actual_processed_positions"]:
            assert key == "b500_soft_budget"
            assert row["positions"] is None
            assert not row["files"] and not row["repo_id"]
        else:
            assert row["positions"] == expected


def test_plan_without_network(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hub, "_download", lambda *a: pytest.fail("network"))
    monkeypatch.setattr(sys, "argv", ["tala-models", "fetch", "table24", "--cache", str(tmp_path)])
    models.main()
    result = json.loads(capsys.readouterr().out)
    assert len(result["models"]) == 2
    assert result["total_missing_bytes"] == sum(m["bytes"] for m in result["models"])
    assert not list(tmp_path.iterdir())


def bundle():
    return dict(id="foo", status="released", repo_id="group/experiment", revision="a" * 40,
                subfolder="full/foo/step-00038147", files=[
                    dict(path=f, bytes=len(f), sha256=hashlib.sha256(f.encode()).hexdigest())
                    for f in sorted(hub.CORE)])


def test_download_and_repair(monkeypatch, tmp_path):
    r = bundle()
    calls = []

    def transfer(row, item, root, force):
        calls.append((item["path"], force))
        if len(calls) == 1:
            raise OSError("interrupted")
        p = root / row["subfolder"] / item["path"]
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(p.name.encode())
        return p.absolute()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hub, "_download", transfer)
    monkeypatch.setattr(hub.time, "sleep", lambda _: None)
    folder = hub.fetch(r, Path("cache"))
    assert len(calls) == 4
    assert hub.plan(r, Path("cache"))["missing_bytes"] == 0
    assert hub.fetch(r, Path("cache"), offline=True) == folder
    p = folder / "model.safetensors"
    p.write_bytes(b"!" * len(p.name))
    with pytest.raises(ValueError, match="SHA-256"):
        hub.fetch(r, Path("cache"), offline=True)
    hub.fetch(r, Path("cache"))
    assert len(calls) == 5
    assert calls[-1][0] == p.name
    p.unlink()
    p.symlink_to(folder / "release_manifest.json")
    with pytest.raises(ValueError, match="regular file"):
        hub.fetch(r, Path("cache"))
    with pytest.raises(ValueError, match="attempt"):
        hub.fetch(r, tmp_path, attempts=0)


@pytest.mark.parametrize("field,value", [("revision", "main"), ("repo_id", "a/../b"),
                                         ("subfolder", "../foo"), ("id", ".")])
def test_reject_bad_location(field, value):
    with pytest.raises(ValueError):
        hub.validate({**bundle(), field: value})


def test_reject_unsupported_and_unsafe(tmp_path):
    with pytest.raises(ValueError, match="no public bundle"):
        hub.fetch(hub.resolve("b500_soft_budget"), tmp_path)
    with pytest.raises(ValueError, match="missing"):
        hub.validate({**bundle(), "files": bundle()["files"] * 2})
    with pytest.raises(ValueError, match="subfolder"):
        load_pretrained(tmp_path, subfolder="/tmp")
    with pytest.raises(ValueError, match="full"):
        load_pretrained("org/name", revision="main", offline=True)


@pytest.mark.parametrize("loops", [1, 4])
def test_embedding_adapter_and_cache(loops):
    m = tiny_model(loops)
    ids = torch.tensor([[1, 7, 9, 2], [11, 4, 13, 17]])
    segments = torch.tensor([[0, 0, 1, 1]]).expand_as(ids)
    pos = torch.tensor([[0, 1, 0, 1]]).expand_as(ids)
    x = m.embedding(ids).detach().requires_grad_(True)
    trace = []
    h = m.forward_embeddings(x, segments, pos, trace=trace)
    assert len(trace) == 2 * loops
    assert {r["layer"] for r in trace if r["base_owner"]} == {1}
    assert len({r["stage_key"] for r in trace}) == loops
    y = torch.nn.functional.linear(m.output_norm(h), m.embedding.weight)
    torch.testing.assert_close(y, m(ids, segments, pos), rtol=0, atol=0)
    y[:, 2, :3].sum().backward()
    assert torch.count_nonzero(x.grad[:, 2])
    assert not torch.count_nonzero(x.grad[:, [0, 1, 3]])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.layers[0].attention.parameters())
    with pytest.raises(ValueError, match="embeddings"):
        m.forward_embeddings(x[:, :, :-1], segments, pos)
    assert compare_prefixes(m)["passed"]
    assert logical_kv_bytes(m.config)[0] == 2 * (64 + 2 * (16 * loops + 32))
    with pytest.raises(ValueError):
        generate_reference(m, torch.tensor([257]), max_new_tokens=1)


def test_cpu_two_step_resume(tmp_path, monkeypatch):
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    subprocess.run([sys.executable, str(PROJECT / "scripts/make_tiny_packed_data.py"),
                    "--output", str(tmp_path), "--sequences", "8"], check=True)
    args = dict(raw=json.loads((PROJECT / "configs/examples/tiny_tala.json").read_text()),
                data_manifest=tmp_path / "dataset.json", backend="reference", max_steps=2,
                global_batch_size=2, micro_batch_size=2, save_every=1, log_every=1, cpu_reference=True)
    run, resumed = tmp_path / "first", tmp_path / "resumed"
    train(**args, output_dir=run, resume=None)
    train(**args, output_dir=resumed, resume=run / "checkpoint-step-00000001.pt")
    a, b = [torch.load(d / "checkpoint-step-00000002.pt", weights_only=True) for d in (run, resumed)]
    assert a["data_cursor"] == b["data_cursor"]
    assert a["model"].keys() == b["model"].keys()
    assert all(torch.equal(tensor, b["model"][key]) for key, tensor in a["model"].items())


def test_variable_layer_mla_decode():
    from tala.models.variants.nonloop import NonLoopConfig, NonLoopTransformer

    config = NonLoopConfig(architecture_id="variable", mode="mla_by_layer", vocab_size=257,
                           hidden_size=128, num_heads=2, num_layers=3, context_length=64,
                           ffn_hidden_size=256, layer_ranks=(24, 32, 16))
    m = NonLoopTransformer(config).eval()
    result = compare_prefixes(m)
    assert result["cache_allocated_bytes"] == 2 * 7 * 4 * (24 + 32 + 16 + 3 * 32)
