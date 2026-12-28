from __future__ import annotations

import hashlib
import json

import pytest
import torch

from tala.release import generate_reference, load_pretrained
from tala.training.runtime import build_training_model, load_model_config

save_file = pytest.importorskip("safetensors.torch").save_file


@pytest.mark.parametrize(
    ("variant", "paper_version"),
    [("tala", 1), ("tala", 2), ("lt_mla", 1), ("nonloop_tala", 1), ("nonloop_mla", 1),
     ("shared_table_mla", 2), ("direct_embedding_mla", 2)],
)
def test_release_roundtrip(tmp_path, variant, paper_version):
    common = {
        "vocab_size": 73, "num_layers": 2, "hidden_size": 32, "num_heads": 2,
        "head_dim": 16, "position_dim": 8, "ffn_hidden_size": 64, "context_length": 16,
    }
    if variant == "tala":
        raw = dict(common, architecture="tala", recursions=4, group_span=2,
                   base_width=16, stage_widths=[4, 4, 4, 4], tied_stage=True)
    elif variant == "lt_mla":
        raw = dict(common, architecture="lt_mla", recursions=4, latent_width=8,
                   tied_memory=True)
    else:
        architecture = ({"mode": "gall_mla", "base_rank": 16, "stage_rank": 8}
                        if variant == "nonloop_tala" else {"mode": "mla", "rank": 16})
        if variant == "shared_table_mla":
            architecture = {"mode": variant, "base_rank": 16, "stage_rank": 8}
            torch.save({"table": torch.randn(73, 16)}, tmp_path / "TALA_LEARNED_TABLE_INITIALIZATION.pt")
        if variant == "direct_embedding_mla":
            architecture = {"mode": variant, "stage_rank": 8}
            torch.save({f"layers.{i}.attention.token_{kind}.weight": torch.randn(32, 32) * 0.01
                        for i in range(2) for kind in ("k", "v")}, tmp_path / "MLA_DIRECTKV_INITIALIZATION.pt")
        raw = {"model": {
            "vocab_size": 73, "layers": 2, "hidden_size": 32, "heads": 2,
            "head_dim": 16, "positional_dim": 8, "ffn_hidden_size": 64,
            "context_length": 16, "rms_norm_eps": 1e-6, "initializer_std": 0.02,
            "dropout": 0.0,
        }, "architecture": architecture}
    config, looped = load_model_config(raw, backend="reference", initialization_artifact_root=tmp_path)
    original = build_training_model(config, looped).eval()
    config_file = tmp_path / "resolved_config.json"
    config_file.write_text(json.dumps(raw), encoding="utf-8")
    checkpoint = tmp_path / "model.safetensors"
    state = original.state_dict()
    save_file(state, checkpoint)
    manifest = {
        "paper": f"arXiv:2611.39694v{paper_version}", "config_file": config_file.name,
        "weight_dtype": "float32",
        "unique_parameters": sum(x.numel() for x in original.parameters()),
        "physical_layers": config.num_layers, "recursions": config.recursions if looped else 1,
        "context_length": config.context_length, "files": [],
    }

    def write_manifest():
        manifest["files"] = [
            {"path": path.name, "bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (config_file, checkpoint)
        ]
        (tmp_path / "release_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    write_manifest()
    # A release must restore learned states without any training-only initializer.
    for initializer in tmp_path.glob("*_INITIALIZATION.pt"):
        initializer.unlink()
    loaded = load_pretrained(tmp_path)
    assert not loaded.training
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(state[name], tensor)

    ids = torch.tensor([[5, 4, 6, 3, 7]])
    segments = torch.tensor([[0, 0, 1, 1, 1]])
    positions = torch.tensor([[0, 1, 0, 1, 2]])
    with torch.inference_mode():
        logits = loaded(ids, segments, positions)
        assert logits.shape == (1, 5, 73)
        assert logits.isfinite().all()
        torch.testing.assert_close(logits, original(ids, segments, positions), rtol=0, atol=0)
        altered = loaded(torch.tensor([[9, 2, 6, 3, 8]]), segments, positions)
        torch.testing.assert_close(logits[:, 2:4], altered[:, 2:4], rtol=1e-5, atol=1e-6)

    tokens = generate_reference(loaded, ids[0], max_new_tokens=3)
    assert tokens.shape == (3,)
    assert torch.equal(tokens, generate_reference(original, ids[0], max_new_tokens=3))

    content = checkpoint.read_bytes()
    checkpoint.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        load_pretrained(tmp_path)

    state.pop(next(iter(state)))
    save_file(state, checkpoint)
    write_manifest()
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pretrained(tmp_path)
