from unittest.mock import patch

import pytest
import torch

from tala import inference
from tala.baseline_config import BaselineConfig
from tala.config import TALAConfig
from tala.inference import Inference
from tala.models.baseline_transformer import build_baseline_model
from tala.models.loop_transformer import build_model
from tala.models.variants.nonloop import NonLoopConfig, build_nonloop_model


@pytest.mark.parametrize("architecture,backend", [
    ("tala", "batch_factored"), ("tala", "absorbed"),
    ("lt_mla", "absorbed"), ("vanilla_lt", "expanded"), ("tala_swa", "swa_absorbed"),
])
def test_batch_chunked_prefill_keeps_full_parent_banks(architecture, backend):
    kwargs = dict(vocab_size=59, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
                  position_dim=8, ffn_hidden_size=48, context_length=20, recursions=3)
    if architecture in {"tala", "tala_swa"}:
        extra = {"local_window": 4} if architecture == "tala_swa" else {}
        model = build_model(TALAConfig(**kwargs, architecture=architecture, group_span=2,
                                       base_width=28, stage_widths=(12,) * 3, **extra)).eval()
    else:
        rank = 12 if architecture == "lt_mla" else None
        model = build_baseline_model(BaselineConfig(**kwargs, architecture=architecture, latent_width=rank)).eval()
    options = {"compact_group_size": 2} if backend == "batch_factored" else {}
    ordinary = Inference(model, backend=backend, prefill_chunk_size=4, **options)
    chunked = Inference(model, backend=backend, prefill_chunk_size=4,
                        prefill_batch_chunk_size=2, **options)
    ids = torch.randint(0, 59, (5, 13), generator=torch.Generator().manual_seed(31))
    expected, full_cache = ordinary.prefill(ids[:, :6], capacity=16)
    actual, split_cache = chunked.prefill(ids[:, :6], capacity=16)
    assert split_cache.allocated_bytes == full_cache.allocated_bytes
    assert all(bank.shape[0] == ids.shape[0] for bank in split_cache.storage.values())
    if backend == "batch_factored":
        assert [(g.batch_start, g.batch_end) for g in split_cache.token_base.groups] == [(0, 2), (2, 4), (4, 5)]
    for step in range(6, 13):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        actual = chunked.decode(ids[:, step:step + 1], split_cache)
        expected = ordinary.decode(ids[:, step:step + 1], full_cache)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch,width", [("tala", 0), ("lt_mla", 12), ("lt_mla", 28),
                                        ("lpt_mla", 28), ("vanilla_lt", 0)])
def test_public_full_history_cache(arch, width):
    cfg = dict(vocab_size=97, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
               position_dim=8, ffn_hidden_size=64, recursions=4, context_length=24)
    if arch == "tala":
        model = build_model(TALAConfig(**cfg, group_span=2, base_width=28,
                                       stage_widths=(12,)*4)).eval()
        expected_units = 28 + 2*4*12 + 2*8
    else:
        model = build_baseline_model(BaselineConfig(**cfg, architecture=arch,
                                                    latent_width=width or None)).eval()
        expected_units = 2 * (4 if arch == "lt_mla" else 1) * (width + 8)
    ids = torch.randint(0, 97, (2, 15), generator=torch.Generator().manual_seed(3))
    variants = ("expanded",) if arch == "vanilla_lt" else ("expanded", "reconstruct", "absorbed")
    if arch == "tala":
        ids[:, 12] = ids[0, 2]
        variants += ("token_indexed","token_hybrid")
    for backend in variants:
        decoder = Inference(model, backend=backend)
        logits, cache = decoder.prefill(ids[:, :8], capacity=16)
        pointers = {k: bank.data_ptr() for k, bank in cache.storage.items()}
        for end in range(8,16):
            prefix = ids[:, :end]
            with torch.inference_mode():
                oracle = model(prefix, torch.zeros_like(prefix),
                               torch.arange(prefix.shape[-1])[None].expand(2,-1))[:, -1]
            torch.testing.assert_close(logits, oracle, atol=1e-5, rtol=1e-4)
            assert cache.length == end
            if end < 15:
                logits = decoder.decode(ids[:, end:end+1], cache)
            else:
                break
        assert pointers == {k: bank.data_ptr() for k, bank in cache.storage.items()}
        if backend in {"token_indexed","token_hybrid"}:
            assert cache.token_base.next_slot.item() == ids.unique().numel()
            assert "unique_base" in cache.inventory()
            assert not any(key[-1] == "base" for key in cache.storage)
            assert bool(cache.token_base.decoded) == (backend=="token_hybrid")
        elif backend != "expanded":
            assert cache.allocated_bytes == expected_units * 2 * 16 * 4
        with pytest.raises(ValueError):
            Inference(model, backend=backend).decode(ids[:, :1], cache)
        swapped, _ = decoder.prefill(ids.flip(0)[:, :8], capacity=16)
        initial, _ = decoder.prefill(ids[:, :8], capacity=16)
        torch.testing.assert_close(swapped, initial.flip(0))
        cache.reset()
        assert cache.length == cache.allocated_bytes == 0


@pytest.mark.parametrize("architecture", ("nonloop_tala","nonloop_mla","tala_swa","lpt_mla_swa"))
def test_variant_cache_through_window_wrap(architecture):
    common = dict(vocab_size=97,num_layers=2,hidden_size=32,num_heads=2,head_dim=16,
                  position_dim=8,ffn_hidden_size=64,context_length=24)
    if architecture == "nonloop_tala":
        model = build_nonloop_model(NonLoopConfig(architecture_id="test",mode="gall_mla",
                                                 base_rank=28,stage_rank=12,**common))
    elif architecture == "nonloop_mla":
        model = build_nonloop_model(NonLoopConfig(architecture_id="test",mode="mla",
                                                 mla_rank=28,**common))
    elif architecture == "tala_swa":
        model = build_model(TALAConfig(architecture=architecture,recursions=3,group_span=2,
                                       local_window=4,base_width=28,stage_widths=(12,)*3,**common))
    else:
        model = build_baseline_model(BaselineConfig(architecture=architecture,recursions=3,
                                                    local_window=4,latent_width=28,**common))
    model.eval()
    ids = torch.randint(0,97,(2,14),generator=torch.Generator().manual_seed(22))
    ids[:,10] = ids[0,1]
    sliding = architecture.endswith("_swa")
    backends = ("swa_absorbed","swa_reconstruct") if sliding else ("expanded","absorbed","reconstruct")
    if architecture == "nonloop_tala":
        backends += ("token_indexed","token_hybrid")
    for backend in backends:
        decoder = Inference(model,backend=backend)
        for initial in (3, 6):
            cached, cache = decoder.prefill(ids[:,:initial],capacity=14)
            for end in range(initial,15):
                prefix = ids[:,:end]
                with torch.inference_mode():
                    expected = model(prefix,torch.zeros_like(prefix),
                                     torch.arange(end)[None].expand(2,-1))[:,-1]
                torch.testing.assert_close(cached,expected,atol=1e-5,rtol=1e-4)
                assert cache.length == end
                if end < 14:
                    cached = decoder.decode(ids[:,end:end+1],cache)
            if sliding:
                assert all(bank.shape[-2]==4 for key,bank in cache.storage.items()
                           if key[-1].startswith("local_"))


@pytest.mark.parametrize("arch", ("tala", "lt_mla", "lpt_mla", "vanilla_lt", "nonloop_tala", "nonloop_mla"))
def test_tiled_ffn_preserves_prefill_history_and_logits(arch):
    common = dict(
        vocab_size=97, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
        position_dim=8, ffn_hidden_size=64, context_length=24,
    )
    if arch == "tala":
        cfg = TALAConfig(**common, recursions=4, group_span=2, base_width=28, stage_widths=(12,) * 4)
        model = build_model(cfg)
    elif arch.startswith("nonloop_"):
        mode = "gall_mla" if arch == "nonloop_tala" else "mla"
        ranks = dict(base_rank=28, stage_rank=12) if mode == "gall_mla" else dict(mla_rank=12)
        model = build_nonloop_model(NonLoopConfig(architecture_id="test", mode=mode, **common, **ranks))
    else:
        rank = None if arch == "vanilla_lt" else 12
        model = build_baseline_model(BaselineConfig(**common, recursions=4, architecture=arch, latent_width=rank))
    model.eval()
    ids = torch.randint(0, 97, (2, 19), generator=torch.Generator().manual_seed(34))
    for backend in (("expanded",) if arch == "vanilla_lt" else ("expanded", "absorbed")):
        full = Inference(model, backend=backend)
        chunked = Inference(model, backend=backend, prefill_chunk_size=4)
        reference_logits, reference = full.prefill(ids[:, :13], capacity=19)
        with patch.object(inference, "project_head", wraps=inference.project_head) as head:
            logits, cache = chunked.prefill(ids[:, :13], capacity=19)
        assert head.call_count == 1
        assert cache.length == reference.length == 13
        assert cache.allocated_bytes == reference.allocated_bytes
        assert cache.storage.keys() == reference.storage.keys()
        for name, bank in cache.storage.items():
            torch.testing.assert_close(bank[..., :13, :], reference.storage[name][..., :13, :],
                                       atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(logits, reference_logits, atol=1e-5, rtol=1e-4)
        assert torch.isfinite(logits).all()
        for index in range(13, 19):
            token = ids[:, index:index + 1]
            torch.testing.assert_close(chunked.decode(token, cache), full.decode(token, reference),
                                       atol=1e-5, rtol=1e-4)
