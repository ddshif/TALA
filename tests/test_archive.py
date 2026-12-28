"""Release archive regression tests. All checks run offline."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tala import hub
from tala.cli import models
from tala.models.softbank import Policy, SoftBank
from tala.validation import check_reference, tiny_model, PROMPTS


def test_fixed_archive_revisions():
    index = json.loads(Path(hub.REGISTRY).with_name("archive.json").read_text())
    rows = hub.catalog()
    public = [r for r in rows if r["status"] == "released"]
    assert len(public) == 6 + len(index)
    assert len({(r["repo_id"], r["subfolder"]) for r in public}) == len(public)
    assert len({next(f["sha256"] for f in r["files"] if f["path"] == "model.safetensors")
                for r in public}) == len(public)
    by_name = {row["id"]: row for row in rows}
    for row in index:
        item = by_name[row["id"]]
        assert item["repo_id"] == "zdh2026/TALA-All-94-Checkpoints"
        assert item["paper_refs"]
        assert item["verified_backend"] in {"expanded", "swa_reconstruct", None}
        assert item["expected_batch"][0] == item["expected_ids"]
        assert all(len(batch) == 4 for batch in item["expected_batch"])
        assert item["subfolder"].endswith("/step-%08d" % item["recipe_step"])
        assert item["license"] == "apache-2.0"
        if item["stage"] == "trajectory":
            assert item["family"] == "discovery"
            assert item["positions"] == item["recipe_step"] * 393216
            assert item["paper_nll"] is None and item["paper_sft_ruler13"] is None
            assert not item["aliases"]
        if item["family"] == "discovery":
            assert item["adapter"] == "adapters/softbank.py"
            assert item["verified_backend"] is None
    assert hub.resolve("lt_mla_l26_100b")["stage"] == "base"
    assert hub.resolve("sft_lt_mla_l26_100b")["stage"] == "sft"


def test_alias_and_family_deduplication():
    rows = hub.catalog()
    canonical = hub.resolve("r04_tala_b448_s112")
    if canonical["status"] == "released":
        assert hub.resolve("g12_tala_b448_s112") == canonical
        sharing = models.select(SimpleNamespace(action="fetch", name="sharing_span"))
        assert sharing.count(canonical) == 1
    selected = models.select(SimpleNamespace(action="fetch", name="all"))
    assert selected == [row for row in rows if row["status"] == "released"]
    assert all(row["id"] not in {"g12_tala_b448_s112", "b500_soft_budget"} for row in selected)


def test_reference_only_reports_no_cache():
    from tala.release import generate_reference
    model = tiny_model()
    expected = [generate_reference(model, torch.tensor(ids), max_new_tokens=4).tolist() for ids in PROMPTS]
    result = check_reference(model, expected)
    assert result["passed"] and result["backend"] == "full-prefix"
    assert result["max_abs_error"] is result["cache_allocated_bytes"] is None
    with pytest.raises(ValueError, match="continuation"):
        check_reference(model, [[-1] * 4] * 2)


def test_b150_meta_contract():
    cfg = dict(architecture="R4_SOFT_BANK_150M", layers=12, hidden_size=768, loops=4, heads=12,
               vocab_size=50257, head_dim=64, context_length=4096, ffn_hidden_size=3072,
               rms_norm_eps=1e-6, gate_temperature=1.0)
    with torch.device("meta"):
        model = SoftBank(cfg)
    assert len(model.state_dict()) == 114
    assert sum(p.numel() for p in model.parameters()) == 151868160
    assert model.policy.legal.dtype == torch.bool
    assert "policy.ema_k" not in model.state_dict() and "policy.ema_v" not in model.state_dict()
    with pytest.raises(ValueError, match="expected B150"):
        SoftBank({**cfg, "loops": 2})


def test_gate_visibility():
    policy = Policy(SimpleNamespace(layers=1, heads=2, loops=4))
    banks = [(torch.full((1, 2, 2, 1), float(i)), torch.full((1, 2, 2, 1), float(10 * i)))
             for i in range(4)]
    for r in range(4):
        a = policy.read(0, r, banks, 0)
        b = policy.read(0, r, banks, 1)
        torch.testing.assert_close(a, torch.full_like(a, r / 2))
        torch.testing.assert_close(b, torch.full_like(b, r * 5))
