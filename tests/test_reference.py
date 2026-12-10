from __future__ import annotations

import math
import json
import unittest
from pathlib import Path
from unittest import mock

import torch

from tala import (
    BaselineConfig,
    NonLoopConfig,
    StrongKVConfig,
    TALAConfig,
    build_baseline_model,
    build_model,
    build_nonloop_model,
    build_strong_kv_model,
    build_loop_paper_model,
    load_loop_paper_config,
    load_nonloop_paper_config,
)
from tala.accounting.resources import summarize
from tala.data.synthetic import synthetic_packed_batch
from tala.training.schedule import WSDConfig, learning_rate_for_step
from tala.training.runtime import _validate_resume_payload, resolve_runtime


class ReferenceTests(unittest.TestCase):
    def test_tiny_packed_forward_backward(self) -> None:
        cfg = TALAConfig(
            vocab_size=257,
            num_layers=2,
            hidden_size=128,
            num_heads=2,
            head_dim=64,
            position_dim=32,
            ffn_hidden_size=512,
            recursions=4,
            context_length=16,
            group_span=2,
            base_width=64,
            stage_widths=(16, 16, 16, 16),
        )
        batch = synthetic_packed_batch(
            vocab_size=cfg.vocab_size,
            sequence_length=8,
            batch_size=1,
            seed=11,
            step=1,
            device="cpu",
        )
        model = build_model(cfg)
        loss = model(
            batch.input_ids,
            batch.segment_ids,
            batch.position_ids,
            labels=batch.labels,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_packed_target_boundaries(self) -> None:
        batch = synthetic_packed_batch(
            vocab_size=257,
            sequence_length=32,
            batch_size=2,
            seed=12,
            step=3,
            device="cpu",
        )
        boundary = batch.segment_ids[:, :-1] != batch.segment_ids[:, 1:]
        self.assertTrue(torch.all(batch.labels[:, :-1][boundary] == -100))
        for row in range(batch.segment_ids.shape[0]):
            for segment in batch.segment_ids[row].unique():
                positions = batch.position_ids[row][batch.segment_ids[row] == segment]
                self.assertTrue(torch.equal(positions, torch.arange(len(positions))))

    def test_paper_resource_anchors(self) -> None:
        tala = summarize(TALAConfig.paper_tala_l18())
        e77e = summarize(TALAConfig.paper_tala_swa_e77e())
        vanilla = summarize(BaselineConfig.paper_vanilla_l18())
        lt_mla = summarize(BaselineConfig.paper_lt_mla_l18())
        lpt_mla = summarize(BaselineConfig.paper_lpt_mla_l18())
        lpt_swa = summarize(BaselineConfig.paper_lpt_mla_swa_l18())
        self.assertEqual(tala.unique_parameters, 445_937_312)
        self.assertEqual(e77e.unique_parameters, 468_279_008)
        self.assertTrue(math.isclose(tala.kv_bytes_per_token_per_physical_layer, 1550.2222222222222))
        self.assertTrue(math.isclose(e77e.kv_bytes_per_token_per_physical_layer, 947.8888888888889))
        self.assertEqual(vanilla.unique_parameters, 452_753_280)
        # Exact source-ledger values; the paper-facing tables round these to M.
        self.assertEqual(lt_mla.unique_parameters, 414_933_696)
        self.assertEqual(lpt_mla.unique_parameters, 450_775_872)
        self.assertEqual(lpt_swa.unique_parameters, 444_304_368)
        self.assertEqual(vanilla.kv_bytes_per_token_per_physical_layer, 18_496)
        self.assertEqual(lt_mla.kv_bytes_per_token_per_physical_layer, 1_536)
        self.assertEqual(lpt_mla.kv_bytes_per_token_per_physical_layer, 1_536)
        self.assertEqual(lpt_swa.kv_bytes_per_token_per_physical_layer, 1_547)

    def test_baseline_reference_paths(self) -> None:
        for architecture in ("vanilla_lt", "lt_mla", "lpt_mla", "lpt_mla_swa"):
            cfg = BaselineConfig(
                architecture=architecture,
                vocab_size=257,
                num_layers=2,
                hidden_size=128,
                num_heads=2,
                head_dim=64,
                position_dim=32,
                ffn_hidden_size=256,
                recursions=4,
                context_length=16,
                latent_width=None if architecture == "vanilla_lt" else 32,
                local_window=4 if architecture == "lpt_mla_swa" else None,
            )
            batch = synthetic_packed_batch(
                vocab_size=cfg.vocab_size,
                sequence_length=8,
                batch_size=1,
                seed=13,
                step=1,
                device="cpu",
            )
            model = build_baseline_model(cfg)
            loss = model(
                batch.input_ids,
                batch.segment_ids,
                batch.position_ids,
                labels=batch.labels,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_nonloop_skip_first_reference_path(self) -> None:
        cfg = NonLoopConfig(
            architecture_id="tala_skip_first_reallocated",
            mode="gall_mla_no_l1_stage",
            vocab_size=257,
            num_layers=2,
            hidden_size=128,
            num_heads=2,
            head_dim=64,
            position_dim=32,
            ffn_hidden_size=256,
            context_length=16,
            base_rank=32,
            stage_rank=8,
            stage_start_layer=2,
        )
        batch = synthetic_packed_batch(
            vocab_size=cfg.vocab_size,
            sequence_length=8,
            batch_size=1,
            seed=14,
            step=1,
            device="cpu",
        )
        model = build_nonloop_model(cfg)
        self.assertIsNone(model.layers[0].attention.stage)
        self.assertIsNotNone(model.layers[1].attention.stage)
        loss = model(
            batch.input_ids,
            batch.segment_ids,
            batch.position_ids,
            labels=batch.labels,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_nonloop_h12_reference_paths(self) -> None:
        configurations = (
            NonLoopConfig(
                architecture_id="mla_by_layer_test", mode="mla_by_layer",
                vocab_size=257, num_layers=2, hidden_size=128,
                num_heads=2, head_dim=64, position_dim=32,
                ffn_hidden_size=256, context_length=16,
                layer_ranks=(16, 8),
            ),
            NonLoopConfig(
                architecture_id="split_base_test", mode="split_base_mla",
                vocab_size=257, num_layers=2, hidden_size=128,
                num_heads=2, head_dim=64, position_dim=32,
                ffn_hidden_size=256, context_length=16,
                base_k_rank=16, base_v_rank=48, stage_rank=8,
            ),
            NonLoopConfig(
                architecture_id="local_base_test", mode="local_base_mla",
                vocab_size=257, num_layers=2, hidden_size=128,
                num_heads=2, head_dim=64, position_dim=32,
                ffn_hidden_size=256, context_length=16,
                base_rank=32, stage_rank=8, local_kind="bigram_linear",
            ),
        )
        for cfg in configurations:
            batch = synthetic_packed_batch(
                vocab_size=cfg.vocab_size,
                sequence_length=8,
                batch_size=1,
                seed=16,
                step=1,
                device="cpu",
            )
            model = build_nonloop_model(cfg)
            loss = model(
                batch.input_ids,
                batch.segment_ids,
                batch.position_ids,
                labels=batch.labels,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_result_free_paper_config_loader(self) -> None:
        raw = {
            "public_config_id": "example-nonloop",
            "science": {
                "architecture_id": "example-nonloop",
                "architecture": {"mode": "mla", "rank": 16},
                "vocab_size": 257,
                "layers": 2,
                "hidden_size": 128,
                "heads": 2,
                "head_dim": 64,
                "rope_dim": 32,
                "ffn_hidden_size": 256,
                "context_length": 16,
                "rms_norm_eps": 1e-6,
                "memory_norm_eps": 1e-6,
                "initializer_std": 0.02,
                "dropout": 0.0,
                "seed": 20261027,
            },
        }
        cfg = load_nonloop_paper_config(raw)
        self.assertEqual(cfg.mode, "mla")
        self.assertEqual(cfg.mla_rank, 16)
        self.assertEqual(cfg.num_layers, 2)

    def test_nonloop_continuation_config_layout(self) -> None:
        raw = {
            "public_config_id": "continuation-example",
            "architecture_id": "continuation-example",
            "model": {
                "vocab_size": 257, "layers": 2, "hidden_size": 128,
                "heads": 2, "head_dim": 64, "positional_dim": 32,
                "ffn_hidden_size": 256, "context_length": 16,
                "rms_norm_eps": 1e-6, "memory_norm_eps": 1e-6,
                "initializer_std": 0.02, "dropout": 0.0,
            },
            "architecture": {"mode": "mla", "rank": 16},
            "training": {"seed": 20261027},
        }
        cfg = load_nonloop_paper_config(raw)
        self.assertEqual(cfg.mode, "mla")
        self.assertEqual(cfg.mla_rank, 16)
        self.assertEqual(cfg.initialization_seed, 20261027)

    def test_nonloop_20b_continuation_runtime_contracts(self) -> None:
        root = Path(__file__).resolve().parents[1]
        paths = sorted((root / "configs/paper/nonloop/continuations/resolved").glob("*.json"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            raw = json.loads(path.read_text(encoding="utf-8"))
            runtime = resolve_runtime(
                raw, world_size=16, max_steps=None,
                global_batch_size=None, micro_batch_size=None,
            )
            self.assertEqual(runtime.total_steps, 38_147, path.name)
            self.assertEqual(runtime.warmup_steps, 264, path.name)
            self.assertEqual(runtime.decay_start_step, 34_332, path.name)
            self.assertEqual(runtime.global_batch_size, 128, path.name)
            self.assertEqual(runtime.micro_batch_size, 1, path.name)
            self.assertEqual(runtime.gradient_accumulation, 8, path.name)
            self.assertEqual(runtime.resume_from_step, 17_166, path.name)
            self.assertEqual(runtime.resume_from_positions, 8_999_927_808, path.name)
            self.assertEqual(runtime.betas, (0.9, 0.95), path.name)
            self.assertEqual(runtime.peak_lr, 6e-4, path.name)
            self.assertEqual(runtime.final_lr, 6e-5, path.name)

    def test_l26_training_runtime_contracts(self) -> None:
        root = Path(__file__).resolve().parents[1] / "configs/paper/fixed_depth/resolved"
        for name in ("tala_l26_100b", "lt_mla_l26_100b"):
            with self.subTest(name=name):
                raw = json.loads((root / f"{name}.json").read_text())
                runtime = resolve_runtime(
                    raw, world_size=32, max_steps=None,
                    global_batch_size=None, micro_batch_size=None,
                )
                self.assertEqual(runtime.total_steps, 190_735)
                self.assertEqual(runtime.warmup_steps, 500)
                self.assertEqual(runtime.decay_start_step, 171_661)
                self.assertEqual(runtime.total_steps - runtime.decay_start_step, 19_074)
                self.assertEqual(runtime.global_batch_size, 128)
                self.assertEqual(runtime.micro_batch_size, 2)
                self.assertEqual(runtime.gradient_accumulation, 2)
                self.assertEqual(runtime.ddp_bucket_cap_mb, 200)
                self.assertFalse(runtime.static_graph)
                self.assertEqual(runtime.precision, "bf16")
                self.assertEqual(runtime.total_steps * runtime.global_batch_size * 4096,
                                 raw["science"]["total_processed_positions"])

    def test_nonloop_continuation_requires_exact_full_state_parent(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = sorted(
            (root / "configs/paper/nonloop/continuations/resolved").glob("*.json")
        )[0]
        runtime = resolve_runtime(
            json.loads(path.read_text(encoding="utf-8")),
            world_size=16,
            max_steps=None,
            global_batch_size=None,
            micro_batch_size=None,
        )
        payload = {
            "model": {},
            "optimizer": {},
            "completed_step": 17_166,
            "consumed_positions": 8_999_927_808,
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_states": [torch.empty(0, dtype=torch.uint8) for _ in range(16)],
            "data_cursor": {"global_sequence": 17_166 * 128},
        }
        _validate_resume_payload(payload, runtime)
        payload["completed_step"] += 1
        with self.assertRaisesRegex(ValueError, "requires completed_step=17166"):
            _validate_resume_payload(payload, runtime)

    def test_loop_paper_config_loader(self) -> None:
        common = {
            "vocab_size": 257, "layers": 2, "hidden_size": 128,
            "heads": 2, "head_dim": 64, "rope_dim": 32,
            "ffn_hidden_size": 256, "loops": 4, "context_length": 16,
            "rms_norm_eps": 1e-6, "initializer_std": 0.02,
            "dropout": 0.0, "seed": 20261027,
        }
        tied = load_loop_paper_config({"science": {
            **common,
            "architecture": {
                "mode": "gall_uniform_tied_stage", "group_size": 2,
                "base_width": 64, "r1_stage_width": 16,
                "late_widths": [16, 16, 16], "tied_stage": True,
            },
        }})
        self.assertIsInstance(tied, TALAConfig)
        self.assertEqual(tied.stage_widths, (16, 16, 16, 16))
        self.assertTrue(tied.tied_stage)

        untied_lt = load_loop_paper_config({
            **common, "family": "LT-small-UntiedKV",
            "architecture": {
                "family": "LT-MLA", "rank_lt": 32,
                "parameters_shared_across_recursions": False,
            },
        })
        self.assertIsInstance(untied_lt, BaselineConfig)
        self.assertEqual(untied_lt.architecture, "lt_mla")
        self.assertFalse(untied_lt.tied_memory)

        nonuniform = load_loop_paper_config({"science": {
            **common, "new_parameter_seed": 20261117,
            "architecture": {
                "mode": "gall12", "group_size": 2, "base_width": 64,
                "late_widths": [32, 16, 16],
            },
        }})
        self.assertIsInstance(nonuniform, TALAConfig)
        self.assertEqual(nonuniform.stage_widths, (0, 32, 16, 16))
        self.assertFalse(nonuniform.tied_stage)

    def test_untied_loop_ablation_forward_backward(self) -> None:
        raw_configs = (
            {
                "vocab_size": 257, "layers": 2, "hidden_size": 128,
                "heads": 2, "head_dim": 64, "rope_dim": 32,
                "ffn_hidden_size": 256, "loops": 4, "context_length": 16,
                "rms_norm_eps": 1e-6, "initializer_std": 0.02,
                "dropout": 0.0, "seed": 20261027,
                "family": "LT-small-UntiedKV",
                "architecture": {
                    "family": "LT-MLA", "rank_lt": 32,
                    "parameters_shared_across_recursions": False,
                },
            },
            {"science": {
                "vocab_size": 257, "layers": 2, "hidden_size": 128,
                "heads": 2, "head_dim": 64, "rope_dim": 32,
                "ffn_hidden_size": 256, "loops": 4, "context_length": 16,
                "rms_norm_eps": 1e-6, "initializer_std": 0.02,
                "dropout": 0.0, "seed": 20261027,
                "new_parameter_seed": 20261117,
                "architecture": {
                    "mode": "gall12", "group_size": 2, "base_width": 64,
                    "late_widths": [32, 16, 16],
                },
            }},
        )
        batch = synthetic_packed_batch(
            vocab_size=257, sequence_length=8, batch_size=1,
            seed=17, step=1, device="cpu",
        )
        for raw in raw_configs:
            model = build_loop_paper_model(load_loop_paper_config(raw))
            loss = model(
                batch.input_ids, batch.segment_ids, batch.position_ids,
                labels=batch.labels,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_strong_kv_reference_paths(self) -> None:
        configurations = (
            StrongKVConfig(
                architecture_id="gqa_test",
                mode="gqa",
                vocab_size=257,
                num_layers=2,
                hidden_size=128,
                num_heads=2,
                head_dim=64,
                position_dim=32,
                ffn_hidden_size=256,
                context_length=16,
                kv_heads=1,
            ),
            StrongKVConfig(
                architecture_id="clla_test",
                mode="clla_share2",
                vocab_size=257,
                num_layers=2,
                hidden_size=128,
                num_heads=2,
                head_dim=64,
                position_dim=32,
                ffn_hidden_size=256,
                context_length=16,
                rank=32,
            ),
            StrongKVConfig(
                architecture_id="yoco_test",
                mode="yoco_swa",
                vocab_size=257,
                num_layers=2,
                hidden_size=128,
                num_heads=2,
                head_dim=64,
                position_dim=32,
                ffn_hidden_size=256,
                context_length=16,
                self_layers=1,
                cross_layers=1,
                local_window=4,
            ),
        )
        for cfg in configurations:
            batch = synthetic_packed_batch(
                vocab_size=cfg.vocab_size,
                sequence_length=8,
                batch_size=1,
                seed=15,
                step=1,
                device="cpu",
            )
            model = build_strong_kv_model(cfg)
            loss = model(
                batch.input_ids,
                batch.segment_ids,
                batch.position_ids,
                labels=batch.labels,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_strong_kv_propagates_optimized_backend(self) -> None:
        configurations = (
            StrongKVConfig(
                architecture_id="gqa_dispatch", mode="gqa", vocab_size=257,
                num_layers=2, hidden_size=128, num_heads=2, head_dim=64,
                position_dim=32, ffn_hidden_size=256, context_length=16,
                kv_heads=1, backend="flex",
            ),
            StrongKVConfig(
                architecture_id="cla_dispatch", mode="cla2_mha", vocab_size=257,
                num_layers=2, hidden_size=128, num_heads=2, head_dim=64,
                position_dim=32, ffn_hidden_size=256, context_length=16,
                backend="flex",
            ),
            StrongKVConfig(
                architecture_id="clla_dispatch", mode="clla_share2", vocab_size=257,
                num_layers=2, hidden_size=128, num_heads=2, head_dim=64,
                position_dim=32, ffn_hidden_size=256, context_length=16,
                rank=32, backend="flex",
            ),
            StrongKVConfig(
                architecture_id="yoco_dispatch", mode="yoco_swa", vocab_size=257,
                num_layers=2, hidden_size=128, num_heads=2, head_dim=64,
                position_dim=32, ffn_hidden_size=256, context_length=16,
                self_layers=1, cross_layers=1, local_window=4, backend="flex",
            ),
        )
        batch = synthetic_packed_batch(
            vocab_size=257, sequence_length=8, batch_size=1,
            seed=19, step=1, device="cpu",
        )

        def fake_attention(query, _key, value, _legal, **kwargs):
            self.assertEqual(kwargs["backend"], "flex")
            self.assertIsNotNone(kwargs["segment_ids"])
            return torch.zeros((*query.shape[:-1], value.shape[-1]), dtype=query.dtype)

        with mock.patch("tala.models.variants.strong_kv.attention", side_effect=fake_attention) as patched:
            for cfg in configurations:
                model = build_strong_kv_model(cfg)
                logits = model(batch.input_ids, batch.segment_ids, batch.position_ids)
                self.assertEqual(logits.shape, (1, 8, 257))
        self.assertGreaterEqual(patched.call_count, 8)
        yoco_windows = [call.kwargs.get("window") for call in patched.call_args_list]
        self.assertIn(4, yoco_windows)

    def test_wsd_indexing(self) -> None:
        cfg = WSDConfig(peak_lr=6e-4, final_lr=6e-5, warmup_steps=2, decay_start_step=9, total_steps=10)
        self.assertEqual(learning_rate_for_step(cfg, 1), 3e-4)
        self.assertEqual(learning_rate_for_step(cfg, 2), 6e-4)
        self.assertEqual(learning_rate_for_step(cfg, 9), 6e-4)
        self.assertTrue(math.isclose(learning_rate_for_step(cfg, 10), 6e-5))

    def test_invalid_local_window_contract(self) -> None:
        with self.assertRaises(ValueError):
            TALAConfig(local_window=64)


if __name__ == "__main__":
    unittest.main()
