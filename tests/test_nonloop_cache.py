import pytest
import torch

from tala.inference import Inference
from tala.models.variants.nonloop import NonLoopConfig, NonLoopTransformer
from tala.models.variants.strong_kv import StrongKVConfig, StrongKVTransformer
from tala.validation import compare_prefixes


CONFIG = dict(vocab_size=257, hidden_size=128, num_heads=2, num_layers=4, context_length=64,
              ffn_hidden_size=256, architecture_id="test")


@pytest.mark.parametrize("mode,extra", [
    ("cla2_mha", {}), ("clla_share2", {"rank": 32}), ("gqa", {"kv_heads": 1}),
    ("yoco_swa", {"self_layers": 2, "cross_layers": 2, "local_window": 2}),
])
def test_reference_controls(mode, extra):
    model = StrongKVTransformer(StrongKVConfig(**CONFIG, mode=mode, **extra)).eval()
    result = compare_prefixes(model, backend="reference_kv")
    if mode == "clla_share2":
        assert result["cache_allocated_bytes"] == 2 * 7 * 4 * (2 * 32 + 4 * 32)
    if mode == "gqa":
        assert result["cache_allocated_bytes"] == 2 * 7 * 4 * 4 * (2 * 64 + 32)
    with pytest.raises(ValueError, match="reference_kv"):
        Inference(model, backend="absorbed")


@pytest.mark.parametrize("mode,extra", [
    ("dense_mha", {}), ("direct_token_mha", {}), ("memory_attn_core", {}),
    ("table_k_mha", {}), ("table_v_mha", {}), ("table_kv_mha", {}),
    ("gall_mla_no_l1_stage", dict(base_rank=32, stage_rank=8, stage_start_layer=2)),
    ("split_base_mla", dict(base_k_rank=16, base_v_rank=16, stage_rank=8)),
    ("mha_factorized_base", dict(base_rank=32)),
    *[("local_base_mla", dict(base_rank=32, stage_rank=8, local_kind=k,
                              **(dict(hash_rows=256, hash_rank=8) if k == "hashed_bigram" else {})))
      for k in ("bigram_linear", "depthwise_conv4", "context_gate", "hashed_bigram")],
])
def test_reference_ablations(mode, extra):
    model = NonLoopTransformer(NonLoopConfig(**CONFIG, mode=mode, **extra)).eval()
    if model.local_base_writer is not None:
        with torch.no_grad():
            # Force a nonzero perturbation to expose missing previous-token context.
            for p in model.local_base_writer.parameters():
                p.add_(0.01)
    assert compare_prefixes(model, backend="reference_kv")["passed"]


@pytest.mark.parametrize("mode", ["shared_table_mla", "direct_embedding_mla"])
def test_initialized_ablation_cache(tmp_path, mode):
    artifact = tmp_path / "init.pt"
    if mode == "shared_table_mla":
        torch.save({"table": torch.randn(257, 32)}, artifact)
        kwargs = dict(initial_table_path=str(artifact), base_rank=32)
    else:
        torch.save({f"layers.{i}.attention.token_{which}.weight": 0.01 * torch.randn(128, 128)
                    for i in range(4) for which in ("k", "v")}, artifact)
        kwargs = dict(initial_projection_path=str(artifact))
    cfg = NonLoopConfig(**CONFIG, mode=mode, stage_rank=8, **kwargs)
    model = NonLoopTransformer(cfg).eval()
    assert compare_prefixes(model, backend="reference_kv")["passed"]
