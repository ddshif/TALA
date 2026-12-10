import pytest
import torch

from tala.inference_compact import CompactTokenIndex, prepare_parallel_bank

pytest.importorskip("triton")
from tala.inference_compact_grouped import BLOCK_N, grouped_base_products


def make_bank(device, dtype):
    prompts = torch.stack((torch.zeros(180), torch.arange(180) % 97, torch.arange(180) % 61)).to(
        device=device, dtype=torch.long
    )
    dictionary = torch.randn((128, 64), device=device).to(dtype)
    index = CompactTokenIndex(prompts, capacity=192, vocab_size=128, group_size=1)
    prepare_parallel_bank(dictionary, index, heads=19, capacity=192, stage_width=64, heterogeneous=True)
    return dictionary, index


def test_grouped_base_reserves_real_dictionary_width_and_captures_only_mutable_rows():
    dictionary, index = make_bank("cpu", torch.float32)
    bank = index.heterogeneous
    expected_widths = [g.active_ids.numel() for g in index.groups]
    assert expected_widths == [13, 109, 73]
    assert bank.bank.shape == (sum(expected_widths), dictionary.shape[-1])
    assert len(bank.score_blocks) == 1
    assert bank.score_blocks[0] == (0, 3, max(expected_widths))
    rows_by_group = [0] * len(expected_widths)
    for group, m, n in bank.score_tiles.tolist():
        assert m in (0, 1)
        assert n*BLOCK_N < expected_widths[group]
        rows_by_group[group] += 1
    assert rows_by_group == [2, 4, 4]
    assert all(g.base_bank.untyped_storage().data_ptr() == bank.bank.untyped_storage().data_ptr()
               for g in index.groups)
    restorable = index.capture_checkpoint()
    live = [p for p, _ in restorable if p.untyped_storage().data_ptr() == bank.bank.untyped_storage().data_ptr()]
    assert [v.shape[0] for v in live] == [1,1,1]
    index.append(torch.tensor([[80], [121], [83]]), 180, dictionary)
    for g, novel in zip(index.groups, (80,121,83), strict=True):
        dst = int(g.position_slots[0,180])
        torch.testing.assert_close(g.base_bank[dst], dictionary[novel], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM80 CUDA grouped GEMM required")
@pytest.mark.parametrize("compensated", [False, True])
def test_grouped_mma_matches_torch_at_feature_and_group_tails(compensated):
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("test uses the production SM80 geometry")
    torch.manual_seed(23)
    _, index = make_bank("cuda", torch.bfloat16)
    bank = index.heterogeneous
    left = torch.randn((3,19,64), device="cuda")
    beta = grouped_base_products(left, bank, score=True, compensated=compensated)
    descriptor = bank.descriptors.tolist()
    mass = torch.zeros_like(beta)
    for i,g in enumerate(index.groups):
        _, heads, offset, width, _, stride = descriptor[i]
        rows = beta[offset:offset+heads*stride].view(heads,stride)
        high = left[i].bfloat16()
        expected = high.float() @ g.base_bank.T.float()
        if compensated:
            expected += (left[i] - high.float()).bfloat16().float() @ g.base_bank.T.float()
        torch.testing.assert_close(rows[:,:width], expected, atol=1e-4, rtol=1e-5)
        mass[offset:offset+heads*stride].view(heads,stride)[:,:width].copy_(torch.rand_like(rows[:,:width]))
    result = grouped_base_products(mass, bank, score=False, compensated=compensated, output_shape=left.shape)
    for i,g in enumerate(index.groups):
        _, heads, offset, width, _, stride = descriptor[i]
        rows = mass[offset:offset+heads*stride].view(heads,stride)[:,:width]
        high = rows.bfloat16()
        expected = high.float() @ g.base_bank.float()
        if compensated:
            expected += (rows-high.float()).bfloat16().float() @ g.base_bank.float()
        torch.testing.assert_close(result[i], expected, atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton test")
@pytest.mark.parametrize("contiguous", [False, True])
def test_active_bank_append_obeys_batch_stride_and_deduplicates_a_novel_id(contiguous):
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80")
    dictionary = torch.arange(31 * 64,device="cuda",dtype=torch.float32).reshape(31,64).bfloat16()
    prefix = torch.tensor([[1,2,3,4],[3,2,1,3],[2,2,2,2]],device="cuda").repeat(1,32)
    state = CompactTokenIndex(prefix,capacity=192,vocab_size=31,group_size=3)
    prepare_parallel_bank(dictionary,state,heads=4,capacity=192,stage_width=64,heterogeneous=True)
    payload = torch.tensor([[1,22,19,18],[29,3,22,13],[30,11,24,23]],device="cuda")
    token = payload[:,1:2]
    if contiguous:
        token = token.contiguous()
    assert token.stride(0) == (1 if contiguous else 4)
    state.append(token,128,dictionary)
    group = state.groups[0]
    assigned = group.position_slots[:,128].long()
    torch.testing.assert_close(group.base_bank[assigned],dictionary[token[:,0]],rtol=0,atol=0)
    assert assigned.unique().numel()==3
    payload[0,2] = payload[1,2] = 25
    next_token = payload[:,2:3]
    state.append(next_token.contiguous() if contiguous else next_token,129,dictionary)
    assigned = group.position_slots[:,129].long()
    torch.testing.assert_close(group.base_bank[assigned],dictionary[payload[:,2]],rtol=0,atol=0)
    assert assigned[0].item()==assigned[1].item()


@pytest.mark.parametrize("precision", [None, "score", "value", "both"])
def test_grouped_prefill_keeps_precision_options_out_of_cache_construction(precision):
    from tala import TALAConfig, build_model
    from tala.inference import Inference

    config = TALAConfig(vocab_size=29, num_layers=2, hidden_size=64, num_heads=4, head_dim=16,
                        position_dim=8, ffn_hidden_size=96, context_length=192, group_span=2,
                        base_width=64, stage_widths=(16,)*4, recursions=4)
    model = build_model(config).eval()
    tokens = torch.arange(2*160).view(2,160).remainder(config.vocab_size)
    candidate = Inference(model, backend="batch_factored_fused_parallel_bf16_stage_tokenmajor_bucketed_tc",
                          compact_persistent_bank=True, compact_grouped_mma=True,
                          compact_grouped_compensation=precision)
    logits,cache = candidate.prefill(tokens,capacity=192)
    assert tuple(logits.shape) == (2,29)
    assert cache.length == 160
    assert cache.token_base.heterogeneous is not None
    assert candidate.compact_grouped_compensation == precision


@pytest.mark.parametrize("backend,group_size", [("grouped_base_singleton_tc",1),("grouped_base_contig4_tc",4)])
def test_named_grouped_prefill_matches_explicit_flags(backend,group_size):
    from tala import TALAConfig, build_model
    from tala.inference import Inference

    config = TALAConfig(vocab_size=29, num_layers=2, hidden_size=64, num_heads=4, head_dim=16,
                        position_dim=8, ffn_hidden_size=96, context_length=192, group_span=2,
                        base_width=64, stage_widths=(16,)*4, recursions=4)
    model = build_model(config).eval()
    prefix = torch.arange(8*160).view(8,160).remainder(config.vocab_size)
    explicit = Inference(model,backend="batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_split_groups_tc",
                         compact_group_size=group_size,compact_persistent_bank=True,compact_grouped_mma=True,
                         prefill_chunk_size=128)
    named = Inference(model,backend=backend,prefill_chunk_size=128)
    expected,expected_cache = explicit.prefill(prefix,capacity=192)
    observed,observed_cache = named.prefill(prefix,capacity=192)
    assert (named.backend,named.compact_group_size,named.compact_grouped_mma,named.compact_persistent_bank) == (
        explicit.backend,group_size,True,True)
    assert expected_cache.allocated_bytes == observed_cache.allocated_bytes
    torch.testing.assert_close(observed,expected,atol=0,rtol=0)
    with pytest.raises(ValueError,match="fixed group size"):
        Inference(model,backend=backend,compact_group_size=2)


@pytest.mark.parametrize("capacity,prefix_kind,expected", [
    (16,"short","direct"),
    (192,"unique","per_step_gather"),
    (192,"repeated","active_bank"),
])
def test_grouped_capacity_fallback_preserves_one_physical_base(capacity,prefix_kind,expected):
    from tala import TALAConfig, build_model
    from tala.inference import Inference

    config=TALAConfig(vocab_size=2048,num_layers=2,hidden_size=64,num_heads=4,head_dim=16,
        position_dim=8,ffn_hidden_size=96,context_length=192,group_span=2,base_width=64,
        stage_widths=(16,)*4,recursions=4)
    model=build_model(config).eval()
    length={"short":8,"unique":64,"repeated":160}[prefix_kind]
    ids=torch.arange(length)[None]
    if prefix_kind=="repeated":
        ids.zero_()
    engine=Inference(model,backend="grouped_base_singleton_tc")
    initial,cache=engine.prefill(ids,capacity=capacity)
    assert cache.compact_base_path==expected
    stage_total=config.num_layers*sum(config.stage_widths)
    pos_total=config.num_layers*config.position_dim
    assert cache.allocated_bytes <= capacity*(config.base_width+stage_total+pos_total)*4
    if expected=="direct":
        assert cache.direct_decoder.backend=="absorbed"
        assert engine.base_dictionary is None and cache.token_base is None
        assert any(k[-1]=="base" for k in cache.storage)
        token=torch.tensor([[123]])
        reference=Inference(model,backend="absorbed")
        reference_start,reference_cache=reference.prefill(ids,capacity=capacity)
        torch.testing.assert_close(initial,reference_start,atol=0,rtol=0)
        torch.testing.assert_close(engine.decode(token,cache),reference.decode(token,reference_cache),atol=0,rtol=0)
        independent=Inference(model,backend="grouped_base_singleton_tc")
        with pytest.raises(ValueError,match="valid cache from this instance"):
            independent.decode(token,cache)
    else:
        assert not any(k[-1]=="base" for k in cache.storage)
        assert (cache.token_base.groups[0].base_bank is not None)==(expected=="active_bank")
        assert (cache.token_base.parallel_tables is not None)==(expected=="active_bank")
    cache.reset()
    assert cache.direct_decoder is None and cache.compact_base_path is None


def test_capacity_fallback_does_not_catch_unrelated_value_errors(monkeypatch):
    from tala import TALAConfig, build_model
    from tala.inference import Inference
    from tala import inference_compact as compact

    def invalid(*args,**kwargs):
        raise ValueError("deliberately unrelated preparation error")

    config=TALAConfig(vocab_size=29,num_layers=2,hidden_size=64,num_heads=4,head_dim=16,
        position_dim=8,ffn_hidden_size=96,context_length=192,group_span=2,base_width=64,
        stage_widths=(16,)*4,recursions=4)
    engine=Inference(build_model(config).eval(),backend="grouped_base_singleton_tc")
    monkeypatch.setattr(compact,"prepare_parallel_bank",invalid)
    with pytest.raises(ValueError,match="deliberately unrelated preparation error"):
        engine.prefill(torch.zeros(1,160,dtype=torch.long),capacity=192)


def test_dense_compact_prefill_preset_uses_the_qualified_schedule():
    from tala import TALAConfig, build_model
    from tala.inference import Inference

    config = TALAConfig(vocab_size=29, num_layers=2, hidden_size=64, num_heads=4, head_dim=16,
                        position_dim=8, ffn_hidden_size=96, context_length=192, group_span=2,
                        base_width=64, stage_widths=(16,)*4, recursions=4)
    model = build_model(config).eval()
    name = "grouped_base_singleton_dense_prefill_tc"
    default = Inference(model, backend=name)
    explicit = Inference(model, backend=name, prefill_batch_chunk_size=4, prefill_chunk_size=1024)
    assert default.backend == "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_tc"
    assert default.compact_group_size == 1
    assert default.compact_persistent_bank and default.compact_grouped_mma
    assert default._dense_compact_prefill
    assert not Inference(model, backend="grouped_base_singleton_tc")._dense_compact_prefill
    for options in (dict(prefill_batch_chunk_size=8), dict(prefill_chunk_size=512)):
        with pytest.raises(ValueError, match="4-request prefill"):
            Inference(model, backend=name, **options)
    prompt = torch.arange(8*160).view(8,160).remainder(config.vocab_size)
    actual, actual_cache = default.prefill(prompt, capacity=192)
    reference, reference_cache = explicit.prefill(prompt, capacity=192)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert actual_cache.compact_base_path == reference_cache.compact_base_path == "active_bank"
    assert actual_cache.allocated_bytes == reference_cache.allocated_bytes
