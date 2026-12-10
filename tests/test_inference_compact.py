import pytest
import torch

from tala.config import TALAConfig
from tala.inference import Inference
from tala.inference_compact import (
    COMPACT_BACKENDS,
    CompactTokenIndex,
    compact_factored_attention,
    compact_parallel_tables,
    compact_step_tables,
    persistent_parallel_tables,
    prepare_parallel_bank,
    probabilities_and_mass,
)
from tala.models.loop_transformer import build_model
from tala.models.variants.nonloop import NonLoopConfig, build_nonloop_model


@pytest.mark.parametrize("segmented", [False, True])
def test_compact_mass_covers_all_legal_positions(segmented):
    score = torch.tensor([[[1000., 1001., -1000., 1002.], [3., 2., 5., 7.]]])
    base = torch.tensor([[[9., 3., 7.], [1., 4., -2.]]])
    slots = torch.tensor([[[0, 0, 1, 0], [1, 2, 1, 2]]])
    legal = torch.tensor([[[True, False, True, True], [False, False, False, False]]])
    p, m = probabilities_and_mass(score.clone(), base.clone(), slots, 0.25,
                                  segmented=segmented, legal=legal)
    expected = ((score + base.gather(-1, slots)) * 0.25).masked_fill(~legal, -torch.inf)
    expected[:, 1].zero_()
    expected = expected.softmax(-1).masked_fill(~legal, 0.)
    torch.testing.assert_close(p, expected, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(m, torch.zeros_like(base).scatter_add_(-1, slots, expected))
    assert m[:, 0].sum().item() == pytest.approx(1.)
    assert m[:, 1].sum().item() == 0.


@pytest.mark.parametrize("group_size", [1, 2, 3])
def test_compact_index_stays_stable_and_batch_local(group_size):
    prompts = torch.tensor([[4, 9, 4], [6, 2, 8], [5, 5, 5]])
    index = CompactTokenIndex(prompts, capacity=6, vocab_size=10, group_size=group_size)
    initial = {name: tensor.clone() for name,tensor in index.tensors().items() if name.endswith("slots")}
    tail = torch.tensor([[1, 1, 6], [1, 0, 9], [7, 1, 3]])
    for off in range(tail.shape[1]):
        position = prompts.shape[1] + off
        index.append(tail[:, off:off+1], torch.tensor([position]) if off % 2 else position)
    for group in index.groups:
        start, end = group.batch_start, group.batch_end
        mapped = group.active_ids[group.position_slots.long()]
        expected = torch.cat((prompts[start:end], tail[start:end]), dim=1).int()
        torch.testing.assert_close(mapped, expected)
        assert int(group.next_slot) == expected.unique().numel()
    for name,tensor in index.tensors().items():
        if name in initial:
            torch.testing.assert_close(tensor[:, :3], initial[name][:, :3])


@pytest.mark.parametrize("architecture", ["tala", "nonloop_tala"])
@pytest.mark.parametrize("backend",sorted(b for b in COMPACT_BACKENDS if "fused" not in b))
def test_compact_model_reuses_table_across_requests(architecture, backend):
    torch.manual_seed(17)
    kwargs = dict(vocab_size=53, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
                  position_dim=8, ffn_hidden_size=48, context_length=12)
    if architecture == "tala":
        cfg = TALAConfig(**kwargs, group_span=2, base_width=16, stage_widths=(8,)*4, recursions=4)
        model = build_model(cfg).eval()
    else:
        cfg = NonLoopConfig(**kwargs, architecture_id="test", mode="gall_mla",
                            base_rank=16, stage_rank=8)
        model = build_nonloop_model(cfg).eval()
    ids = torch.randint(0, 53, (3, 8))
    ids[:, 5] = 39
    reference = Inference(model, backend="absorbed")
    candidate = Inference(model, backend=backend)
    expected, rc = reference.prefill(ids[:, :4], capacity=8)
    actual, ac = candidate.prefill(ids[:, :4], capacity=8)
    for step in range(4, 8):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        actual = candidate.decode(ids[:, step:step+1], ac)
        expected = reference.decode(ids[:, step:step+1], rc)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert all(key[-1] != "base" for key in ac.storage)
    assert candidate.static_dictionary_bytes == 53 * 16 * 4
    table = candidate.base_dictionary
    candidate.prefill(ids.flip(0)[:, :4], capacity=8)
    assert candidate.base_dictionary is table
    with torch.no_grad():
        model.embedding.weight.add_(1)
    with pytest.raises(ValueError, match="Base writer changed"):
        candidate.prefill(ids[:, :4], capacity=8)


def test_compact_device_position_masks_full_capacity():
    torch.manual_seed(29)
    model = build_model(TALAConfig(
        vocab_size=53, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
        position_dim=8, ffn_hidden_size=48, context_length=16, group_span=2, base_width=16,
        stage_widths=(8,)*4, recursions=4,
    )).eval()
    ids = torch.tensor([[1, 2, 1, 3, 3, 7], [5, 1, 5, 6, 2, 7]])
    decoder = Inference(model, backend="batch_factored", compact_group_size=1)
    _, eager = decoder.prefill(ids[:, :3], capacity=12)
    _, device_pos = decoder.prefill(ids[:, :3], capacity=12)
    with torch.inference_mode():
        for bank in device_pos.storage.values():
            bank[..., 3:, :].fill_(32.)
        device_pos.device_position = torch.tensor([3])
        for offset in range(3, ids.shape[1]):
            expected = decoder.decode(ids[:,offset:offset+1], eager)
            actual = decoder._execute(ids[:,offset:offset+1], device_pos)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            device_pos.device_position.add_(1)


def test_shared_step_tables_keep_valid_mapping_and_bounded_workspace():
    from tala.inference_memory_policy import MemoryPolicy

    dictionary = torch.arange(13 * 4, dtype=torch.float32).view(13, 4)
    ids = torch.tensor([[3, 2, 3], [7, 2, 8]])
    index = CompactTokenIndex(ids, capacity=5, vocab_size=13, group_size=1)
    index.append(torch.tensor([[9], [10]]), 3)
    tables = compact_step_tables(dictionary, index, heads=2, length=4, stage_width=8)
    for i, group in enumerate(index.groups):
        seen = torch.cat((ids[i], torch.tensor([9+i])))
        torch.testing.assert_close(tables[i].index_select(0, group.position_slots[0, :4]), dictionary[seen])
    assert set(index.tensors()) == {
        f"compact_{i}_{name}" for i in range(2) for name in
        ("position_slots", "token_to_slot", "active_ids", "next_slot")
    }
    index.memory_policy = MemoryPolicy(profile="throughput_budgeted", decode_workspace_cap_bytes=1)
    with pytest.raises(ValueError, match="WORKSPACE_POLICY_LIMIT: shared active table"):
        compact_step_tables(dictionary, index, heads=2, length=4, stage_width=8)


@pytest.mark.parametrize("token_major", [False, True])
def test_persistent_active_base_matches_gather_and_restores_one_append(token_major):
    ids = torch.tensor([[2, 1, 2, 1, 9, 9, 2], [1, 2, 2, 1, 9, 8, 7], [4, 4, 4, 4, 5, 6, 5]])
    dictionary = torch.arange(11 * 64, dtype=torch.float32).reshape(11, 64)
    options = dict(capacity=32, vocab_size=11, group_size=2, deterministic_mass=True,
                   token_major_prefix=token_major, frequency_buckets=token_major)
    legacy = CompactTokenIndex(ids[:, :4], **options)
    bank = CompactTokenIndex(ids[:, :4], **options)
    if token_major:
        for index in (legacy, bank):
            index.reorder_prefix_banks({(0, 1, "stage"): torch.zeros(3, 32, 8)})
    prepare_parallel_bank(dictionary, bank, heads=2, capacity=32, stage_width=8, split_groups=True)
    owners = [row[2].data_ptr() for row in bank.parallel_tables]
    snapshot = bank.capture_checkpoint()
    # Simulate warmup/capture inserting a new (repeated within group) token.
    bank.append(torch.full((3,1), 10), torch.tensor([4]), dictionary)
    for target, saved in snapshot:
        target.copy_(saved)
    assert all((group.token_to_slot[10] == -1) for group in bank.groups)

    for position in range(4, 7):
        next_token = ids[:, position:position+1]
        legacy.append(next_token, torch.tensor([position]))
        bank.append(next_token, torch.tensor([position]), dictionary)
        expected, _ = compact_parallel_tables(dictionary, legacy, heads=2, length=position+1,
                                               stage_width=8, split_groups=True)
        observed = persistent_parallel_tables(bank, position+1)
        for old, new in zip(expected, observed, strict=True):
            assert old[0] == new[0]
            for expected_tensor, tensor in zip(old[1:3], new[1:3], strict=True):
                torch.testing.assert_close(tensor, expected_tensor, rtol=0, atol=0)
            old_prefix, old_offsets, old_tail, old_next = old[3]
            new_prefix, new_offsets, new_tail, new_next = new[3]
            if token_major:
                assert old_prefix[0] == new_prefix[0]
                torch.testing.assert_close(old_prefix[1], new_prefix[1], rtol=0, atol=0)
            else:
                torch.testing.assert_close(old_prefix, new_prefix, rtol=0, atol=0)
            for expected_tensor, tensor in zip((old_offsets, old_tail, old_next), (new_offsets, new_tail, new_next)):
                torch.testing.assert_close(tensor, expected_tensor, rtol=0, atol=0)
        assert [row[2].data_ptr() for row in bank.parallel_tables] == owners


def test_persistent_active_base_refuses_expansion_beyond_original_base_bytes():
    ids = torch.arange(8)[None, :]
    index = CompactTokenIndex(ids, capacity=8, vocab_size=8, group_size=1)
    with pytest.raises(ValueError, match="exceed original positional Base bytes"):
        prepare_parallel_bank(torch.zeros(8, 32), index, heads=2, capacity=8, stage_width=8)


@pytest.mark.parametrize("limit", [None, 1, 2])
def test_parallel_group_unions_preserve_slots_and_uneven_final_group(limit):
    from types import SimpleNamespace

    torch.manual_seed(77)
    ids = torch.tensor([[1, 1, 1, 2], [3, 5, 6, 2], [0, 0, 2, 0], [8, 8, 8, 8], [1, 4, 5, 5]])
    index = CompactTokenIndex(ids[:, :3], capacity=4, vocab_size=9, group_size=2)
    index.append(ids[:, -1:], torch.tensor([3]))
    table = torch.randn(9, 8)
    position = torch.randn(5, 1, 4, 4)
    stage = torch.randn(5, 4, 4)
    query = torch.randn(5, 2, 1, 10)
    codecs = [SimpleNamespace(up_k=torch.nn.Linear(rank, 12, bias=False),
                              up_v=torch.nn.Linear(rank, 12, bias=False)) for rank in (8, 4)]
    packed, bound = compact_parallel_tables(table, index, heads=2, length=4, stage_width=4, group_limit=limit)
    assert bound >= sum(slots.nbytes + rows.nbytes for _, slots, rows in packed)
    assert [cut.stop - cut.start for cut, _, _ in packed] == ([2, 2, 1] if limit == 1 else [4, 1])
    kwargs = dict(scale=query.shape[-1] ** -0.5, device_position=torch.tensor([2]))
    expected = compact_factored_attention(query, position, table, index, stage, codecs, **kwargs)
    actual = compact_factored_attention(query, position, table, index, stage, codecs,
                                       parallel_tables=packed, **kwargs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_deterministic_mass_prefix_and_incremental_tail_are_request_local():
    prompt = torch.tensor([[1, 1, 2, 3], [1, 4, 4, 4], [6, 6, 6, 6], [0, 1, 2, 3], [7, 7, 8, 8]])
    tail = torch.tensor([[1, 8, 1], [4, 4, 1], [9, 9, 9], [8, 4, 8], [3, 3, 3]])
    index = CompactTokenIndex(prompt, capacity=7, vocab_size=11, group_size=2, deterministic_mass=True)
    for step, values in enumerate(tail.split(1, dim=1), start=4):
        index.append(values, torch.tensor([step]) if step % 2 else step)
    for group in index.groups:
        mass = group.mass
        assert mass.positions.untyped_storage().data_ptr() == index.mass_positions.untyped_storage().data_ptr()
        for row in range(group.batch_end - group.batch_start):
            for token_slot in range(group.active_ids.numel()):
                left, right = mass.offsets[row, token_slot:token_slot + 2].tolist()
                prefix = mass.positions[row, left:right].tolist()
                newest = int(mass.tail_head[row, token_slot]); suffix = []
                while newest >= 0:
                    suffix.append(newest)
                    newest = int(mass.tail_next[row, newest - 4])
                expected = (group.position_slots[row] == token_slot).nonzero().flatten().tolist()
                assert prefix + list(reversed(suffix)) == expected
    packed, estimate = compact_parallel_tables(torch.randn(11, 8), index, heads=2, length=7, stage_width=4)
    for cut, slots, table, mass_state in packed:
        prefix, offsets, heads, links = mass_state
        assert prefix.untyped_storage().data_ptr() == index.mass_positions.untyped_storage().data_ptr()
        assert offsets.shape[-1] == table.shape[1] + 1
        assert heads.shape[-1] == table.shape[1]
        assert links.shape[-1] == 3
        assert slots.shape[0] == cut.stop - cut.start
    assert estimate > 0


@pytest.mark.parametrize("bucketed", [False, True])
def test_token_major_exact_fp64_attention_with_chronological_suffix(bucketed):
    torch.manual_seed(35)
    ids = torch.tensor([[7, 2, 7, 2, 3, 6, 2], [4, 4, 2, 1, 1, 4, 8], [1, 1, 1, 1, 4, 1, 4]])
    batch, length = ids.shape
    prefix_length = 4
    index = CompactTokenIndex(ids[:, :prefix_length], capacity=length, vocab_size=11, group_size=2,
                              token_major_prefix=True, frequency_buckets=bucketed)
    base = torch.randn(11, 5, dtype=torch.float64)
    stage = torch.randn(batch, length, 3, dtype=torch.float64)
    pos = torch.randn(batch, 1, length, 2, dtype=torch.float64)
    qb = torch.randn(batch, 2, 5, dtype=torch.float64)
    qs = torch.randn(batch, 2, 3, dtype=torch.float64)
    qp = torch.randn(batch, 2, 2, dtype=torch.float64)

    def logits_for(b, s, p):
        return ((qb @ b.transpose(-1, -2)) + (qs @ s.transpose(-1, -2))
                + (qp @ p.squeeze(1).transpose(-1, -2))) * 0.25

    sorted_stage, sorted_pos = stage.clone(), pos.clone()
    banks = {(0, 1, "stage"): sorted_stage, (0, 1, "position"): sorted_pos}
    pointers = tuple(bank.untyped_storage().data_ptr() for bank in banks.values())
    index.reorder_prefix_banks(banks)
    for step in range(prefix_length, length):
        index.append(ids[:, step:step+1], torch.tensor([step]) if step % 2 else step)
    assert not any("prefix_positions" in name for name in index.tensors())
    assert tuple(bank.untyped_storage().data_ptr() for bank in banks.values()) == pointers
    torch.testing.assert_close(sorted_stage[:, prefix_length:], stage[:, prefix_length:], rtol=0, atol=0)
    torch.testing.assert_close(sorted_pos[..., prefix_length:, :], pos[..., prefix_length:, :], rtol=0, atol=0)
    sorted_ids = torch.cat((ids[:, :prefix_length].sort(dim=1).values, ids[:, prefix_length:]), dim=1)
    for group in index.groups:
        rows = slice(group.batch_start, group.batch_end)
        torch.testing.assert_close(group.active_ids[group.position_slots.long()], sorted_ids[rows].int())

    p = logits_for(base[ids], stage, pos).softmax(-1)
    ordered_logits = logits_for(base[sorted_ids], sorted_stage, sorted_pos)
    ordered_p = ordered_logits.softmax(-1)
    ref_mass = p.new_zeros((batch, 2, len(base))).scatter_add_(
        -1, ids[:, None].expand_as(p), p,
    )
    packed, _ = compact_parallel_tables(base, index, heads=2, length=length, stage_width=3)
    reduced = torch.zeros_like(ref_mass)
    for rows, slots, table, metadata in packed:
        prefix, offsets, tail_heads, tail_links = metadata
        if bucketed:
            prefix, order = prefix
            counts = offsets.diff(dim=1).gather(1, order.long())
            assert bool((counts[:, 1:] <= counts[:, :-1]).all())
            torch.testing.assert_close(order.sort(dim=1).values,
                                       torch.arange(table.shape[1], dtype=order.dtype).expand_as(order))
        else:
            order = torch.arange(table.shape[1]).repeat(len(slots), 1)
        assert prefix == prefix_length
        for i, row in enumerate(range(rows.start, rows.stop)):
            for active in order[i].tolist():
                left, right = offsets[i, active:active+2].tolist()
                summed = ordered_p[row, :, left:right].sum(dim=-1)
                suffix = int(tail_heads[i, active])
                while suffix >= 0:
                    summed = summed + ordered_p[row, :, suffix]
                    suffix = int(tail_links[i, suffix - prefix_length])
                members = (slots[i] == active).nonzero().flatten()
                if len(members):
                    reduced[row, :, sorted_ids[row, members[0]]] = summed
    torch.testing.assert_close(reduced, ref_mass, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(ordered_p @ sorted_stage, p @ stage, rtol=1e-13, atol=1e-13)


def test_token_major_prefill_preserves_logits_and_reorders_each_chunk_bank():
    torch.manual_seed(37)
    model = build_model(TALAConfig(
        vocab_size=13, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
        position_dim=8, ffn_hidden_size=48, context_length=8, group_span=2, base_width=16,
        stage_widths=(8,)*4, recursions=4,
    )).eval()
    ids = torch.tensor([[7, 2, 7, 2], [4, 4, 2, 1], [2, 1, 3, 2]])
    params = dict(compact_group_size=2, prefill_batch_chunk_size=2)
    ref = Inference(model, backend="batch_factored_fused_parallel_bf16_stage_detmass_tc", **params)
    cand = Inference(model, backend="batch_factored_fused_parallel_bf16_stage_tokenmajor_tc", **params)
    expected, rc = ref.prefill(ids, capacity=8)
    actual, ac = cand.prefill(ids, capacity=8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert ac.storage.keys() == rc.storage.keys()
    assert ac.allocated_bytes == rc.allocated_bytes - ids.numel() * 4
    order = ids.argsort(dim=1, stable=True)
    for key, bank in ac.storage.items():
        prefix = rc.storage[key][..., :ids.shape[1], :]
        order_shape = (ids.shape[0],) + (1,) * (prefix.ndim - 3) + (ids.shape[1], 1)
        torch.testing.assert_close(bank[..., :ids.shape[1], :],
                                   prefix.gather(-2, order.reshape(order_shape).expand_as(prefix)), rtol=0, atol=0)


def test_overlap_request_order_is_deterministic_and_has_no_duplicates():
    from tala.inference_grouping import prefix_overlap_order

    ids = [[1, 2], [7, 8], [1, 2], [7, 8], [1, 2], [7, 8], [1, 2], [7, 8], [10, 11]]
    order = prefix_overlap_order(ids)
    assert order == [0, 2, 4, 6, 1, 3, 5, 7, 8]
    assert order == prefix_overlap_order(ids)
    assert sorted(order) == list(range(len(ids)))
    assert prefix_overlap_order(ids[:4]) == list(range(4))
    assert prefix_overlap_order([[1], [1], [1], [1], [1]]) == list(range(5))


@pytest.mark.parametrize("strategy", ["SINGLETON", "CONTIG4", "OVERLAP4"])
def test_group_strategy_preserves_caller_order_and_request_local_history(monkeypatch, strategy):
    import tala.inference_compact as compact

    def cpu_attention(*args, **kwargs):
        kwargs["fused"] = False
        return compact_factored_attention(*args, **kwargs)

    # Test cache routing and caller order with the existing eager attention
    # reference. The chosen fused reader has its separate CUDA gate.
    monkeypatch.setattr(compact, "compact_factored_attention", cpu_attention)
    torch.manual_seed(110)
    model = build_model(TALAConfig(
        vocab_size=23, num_layers=2, hidden_size=32, num_heads=2, head_dim=16,
        position_dim=8, ffn_hidden_size=48, context_length=8, group_span=2, base_width=16,
        stage_widths=(8,)*4, recursions=4,
    )).eval()
    ids = torch.tensor([[1, 2, 1], [3, 4, 1], [2, 1, 1], [4, 3, 1], [1, 2, 1],
                        [3, 4, 1], [2, 1, 1], [4, 3, 1], [7, 8, 1]])
    tail = torch.arange(9*3).reshape(9, 3).remainder(23)
    reference = Inference(model, backend="batch_factored")
    backend = "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_split_groups_tc"
    candidate = Inference(model, backend=backend, compact_group_strategy=strategy,
                          prefill_batch_chunk_size=4)
    expected, rc = reference.prefill(ids, capacity=7)
    actual, ac = candidate.prefill(ids, capacity=7)
    _, dc = candidate.prefill(ids, capacity=7)
    assert candidate.compact_group_size == (1 if strategy == "SINGLETON" else 4)
    if strategy == "OVERLAP4":
        assert ac.request_order.tolist() == [0, 2, 4, 6, 1, 3, 5, 7, 8]
        assert "request_order" in ac.inventory() and "request_inverse" in ac.inventory()
    else:
        assert ac.request_order is None
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    with torch.inference_mode():
        dc.device_position = torch.tensor([3])
        for bank in dc.storage.values():
            bank[..., 3:, :].fill_(32.)
        for values in tail.split(1, dim=1):
            expected = reference.decode(values, rc)
            actual = candidate.decode(values, ac)
            dynamic = candidate._execute(values, dc)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(dynamic, expected, atol=1e-5, rtol=1e-4)
            dc.device_position.add_(1)
    assert ac.length == dc.length == 6
    ac.reset()
    assert ac.request_order is None and ac.request_inverse is None


def test_vocab_group_split_limits_padding_without_reordering_requests():
    from types import SimpleNamespace
    from tala.inference_compact import _group_blocks

    groups = [SimpleNamespace(active_ids=torch.empty(width)) for width in (7068,5087,7611,13557)]
    ledgers = _group_blocks(groups,4,True)
    assert [len(x) for x in ledgers] == [3,1]
    assert [id(group) for batch in ledgers for group in batch] == [id(group) for group in groups]
    assert all(4 * max(g.active_ids.numel() for g in batch) * len(batch)
               <= 5 * sum(g.active_ids.numel() for g in batch) for batch in ledgers)
    assert len(_group_blocks(groups,4,False)) == 1
