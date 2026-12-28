"""CPU reference comparison on public token IDs, independent of tokenizer caches."""
from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from .config import TALAConfig
from .inference import Inference
from .models.loop_transformer import LoopedTransformer
from .release import load_pretrained
from .hub import verify

PROMPTS = [[42, 17, 42], [11, 47, 222]]
CPU_ATOL = 1e-4
PAPER_V2_T24 = {
    "tala_l18_20b": dict(decode_ms=16.53, max_batch=640, peak_tokens_s=1378.64),
    "lt_mla_l18_20b": dict(decode_ms=15.06, max_batch=624, peak_tokens_s=4941.23),
}


def tiny_model(recursions=4):
    cfg = TALAConfig(vocab_size=257, hidden_size=128, num_heads=2, num_layers=2,
                     group_span=2, ffn_hidden_size=512, base_width=64,
                     stage_widths=(16,) * recursions, recursions=recursions, context_length=64)
    return LoopedTransformer(cfg).eval()


@torch.inference_mode()
def compare_prefixes(model, *, prompts=PROMPTS, steps=4, backend="absorbed"):
    """Compare both requests independently with eager full-prefix logits."""
    ids = torch.tensor(prompts, dtype=torch.long)
    decoder = Inference(model, backend=backend)
    logits, cache = decoder.prefill(ids, capacity=ids.shape[1] + steps)
    full, generated, errors = [], [], []
    for _ in range(steps):
        positions = torch.arange(ids.shape[1])[None].expand_as(ids)
        ref = model(ids, torch.zeros_like(ids), positions)[:, -1]
        if cache.length != ids.shape[1] or not torch.isfinite(logits).all() or not torch.isfinite(ref).all():
            raise ValueError("inconsistent cache length or nonfinite logits")
        error = float((ref - logits).abs().max())
        token = ref.argmax(-1, keepdim=True)
        if error > CPU_ATOL or not torch.equal(token, logits.argmax(-1, keepdim=True)):
            raise ValueError(f"cache parity failed at prefix {ids.shape[1]}, max absolute error {error}")
        errors.append(error)
        full.append(ref[:, :3].tolist())
        generated.append(token)
        ids = torch.cat((ids, token), dim=1)
        logits = decoder.decode(token, cache)
    if cache.length != ids.shape[1] or cache.compact_fallback_reason:
        raise ValueError("cache append failed or backend fell back")
    allocated = cache.allocated_bytes
    cache.reset()
    if cache.length:
        raise ValueError("cache reset failed")
    return dict(backend=decoder.backend, prompts=prompts, greedy_ids=torch.cat(generated, dim=1).tolist(),
                reference_logits_first_three=full, max_abs_error=max(errors), atol=CPU_ATOL,
                cache_allocated_bytes=allocated, batch=len(ids), capacity=ids.shape[1], passed=True)


@torch.inference_mode()
def check_reference(model, expected):
    """Compare full-prefix generation to the pinned export for both prompts."""
    ids = torch.tensor(PROMPTS, dtype=torch.long)
    samples = []
    for _ in range(4):
        positions = torch.arange(ids.shape[1])[None].expand_as(ids)
        logits = model(ids, torch.zeros_like(ids), positions)[:, -1]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite reference logits")
        samples.append(logits[:, :3].tolist())
        ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=1)
    generated = ids[:, -4:].tolist()
    if generated != expected:
        raise ValueError("full-prefix continuation mismatch")
    return dict(backend="full-prefix", prompts=PROMPTS, greedy_ids=generated,
                reference_logits_first_three=samples, max_abs_error=None,
                cache_allocated_bytes=None, batch=len(ids), capacity=None, passed=True)


def check_model(row, root):
    start = time.monotonic()
    root = Path(root)
    if row["status"] == "released":
        verify(row, root, core_only=True)
    model = load_pretrained(root)
    cfg = model.config
    count = sum(p.numel() for p in model.parameters())
    if getattr(cfg, "architecture", "") == "R4_SOFT_BANK_150M":
        layers, loops = cfg.layers, cfg.loops
    else:
        layers, loops = cfg.num_layers, getattr(cfg, "recursions", 1)
    if (count, layers, loops) != (
            row["parameters"], row["layers"], row["recursions"]):
        raise ValueError("local bundle disagrees with the selected model dimensions")
    if row["id"] == "lt_mla_l18_20b" and (
            getattr(cfg, "architecture", "") != "lt_mla" or cfg.latent_width != 160):
        raise ValueError("expected the tied, full-history LT-MLA 160 baseline")
    architecture = getattr(cfg, "architecture", "")
    from .inference_nonloop import MODES
    if getattr(cfg, "mode", None) in MODES:
        backend = "reference_kv"
    elif architecture in {"tala_swa", "lpt_mla_swa"}:
        backend = "swa_absorbed"
    elif architecture == "vanilla_lt":
        backend = "expanded"
    else:
        backend = "absorbed"
    if "verified_backend" in row and row["verified_backend"] is None:
        parity = check_reference(model, row["expected_batch"])
    else:
        parity = compare_prefixes(model, backend=row.get("verified_backend", backend))
        if row.get("expected_batch") and row["expected_batch"] != parity["greedy_ids"]:
            raise ValueError("batch continuation differs from the pinned CPU reference")
    if row.get("expected_ids") and row["expected_ids"] != parity["greedy_ids"][0]:
        raise ValueError("the first continuation differs from the pinned CPU reference")
    manifest = json.loads((root / "release_manifest.json").read_text())
    return dict(id=row["id"], model_revision=row["revision"], parameters=count,
                source="pinned" if row["revision"] else "user-supplied, identity unconfirmed",
                weight_sha256=next(f["sha256"] for f in manifest["files"] if f["path"] == "model.safetensors"),
                logical_bf16_kv_bytes_per_token=row["kv_bytes"], paper_v2_table24=PAPER_V2_T24.get(row["id"]),
                cpu_fp32=parity, check_seconds=time.monotonic() - start, torch=str(torch.__version__))
