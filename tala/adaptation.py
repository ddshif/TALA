"""Single-device, FP32 next-token training and scoring of downloaded bundles.

Designed for small datasets and transparent comparisons. The packed-data
trainer in training.runtime remains the path for multirank pretraining.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
import torch.nn.functional as F

from . import hub
from .release import load_pretrained

FORMAT = "tala_local_adaptation_v1"
STATE = "training_state.pt"
WEIGHTS = "model.safetensors"
CONFIG = "resolved_config.json"
MANIFEST = "release_manifest.json"


def read_examples(*, ids=None, tokens=None, text=None, jsonl=None, offline=False):
    """Return (tokens, first supervised target index) for each independent row."""
    if sum(x is not None for x in (ids, tokens, text, jsonl)) != 1:
        raise ValueError("supply exactly one dataset")
    if ids is not None:
        return [(ids, 1)]
    if tokens is not None:
        rows = json.loads(Path(tokens).read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected a nonempty JSON array of token IDs or arrays")
        return [(row, 1) for row in (rows if isinstance(rows[0], list) else [rows])]
    if offline:
        raise ValueError("use --ids or --tokens for offline runs without tokenizer assets")
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    if text is not None:
        return [(enc.encode_ordinary(Path(text).read_text(encoding="utf-8")), 1)]
    examples = []
    with Path(jsonl).open(encoding="utf-8") as lines:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or any(
                not isinstance(obj.get(k), str) or not obj[k] for k in ("prompt", "completion")
            ):
                raise ValueError(f"expected nonempty prompt and completion at line {n}")
            prompt = enc.encode_ordinary(obj["prompt"])
            completion = enc.encode_ordinary(obj["completion"])
            examples.append((prompt + completion + [enc.eot_token], len(prompt)))
    return examples


def windows(examples, length, vocab):
    """Score every valid target once. Context resets between blocks and documents."""
    if length < 1:
        raise ValueError("block length must be positive")
    blocks = []
    for n, (row, first) in enumerate(examples, 1):
        if not isinstance(row, list) or len(row) < 2 or not 1 <= first < len(row):
            raise ValueError(f"row {n} needs at least two tokens and one target")
        if any(type(t) is not int or not 0 <= t < vocab for t in row):
            raise ValueError(f"invalid token ID in row {n}, expected integers in [0, {vocab})")
        for start in range(0, len(row) - 1, length):
            piece = row[start:start + length + 1]
            skip = max(0, first - start - 1)
            if skip < len(piece) - 1:
                blocks.append((piece, skip))
    if not blocks:
        raise ValueError("dataset has no supervised targets")
    return blocks


def data_digest(blocks):
    return hashlib.sha256(json.dumps(blocks, separators=(",", ":")).encode()).hexdigest()


def _loss(model, block):
    piece, skip = block
    ids = torch.tensor(piece, device=next(model.parameters()).device)
    x = ids[:-1][None]
    positions = torch.arange(x.shape[1], device=x.device)[None]
    logits = model(x, torch.zeros_like(x), positions)[0, skip:]
    labels = ids[1 + skip:]
    loss = F.cross_entropy(logits.float(), labels, reduction="sum")
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite next-token loss")
    return loss, labels.numel()


def prepare(source, device, offline, examples, length):
    root = hub.local_or_cached(source, offline=offline)
    model = load_pretrained(root, backend="reference", device=device)
    if length > model.config.context_length:
        raise ValueError(f"block length exceeds context {model.config.context_length}")
    return root, model, windows(examples, length, model.config.vocab_size)


@torch.no_grad()
def score(source, examples, *, length=128, device="cpu", offline=False):
    root, model, blocks = prepare(source, device, offline, examples, length)
    numerator, count = 0.0, 0
    for block in blocks:
        amount, valid = _loss(model, block)
        numerator += float(amount)
        count += valid
    nll = numerator / count
    return dict(source=str(source), weight_sha256=hub.sha256(root / WEIGHTS),
                dataset_sha256=data_digest(blocks), targets=count, blocks=len(blocks),
                block_size=length, nll=nll, ppl=math.exp(nll) if nll < 709 else None,
                device=device, precision="FP32", torch=str(torch.__version__))


def _entry(path):
    return dict(path=path.name, bytes=path.stat().st_size, sha256=hub.sha256(path))


def _save(output, root, model, optimizer, contract, step, curve):
    """Save an inference bundle plus a separate, private optimizer sidecar."""
    from safetensors.torch import save_file
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".tala-") as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        old = json.loads((root / MANIFEST).read_text())
        meta = {k: old[k] for k in (
            "paper", "config_file", "weight_dtype", "unique_parameters",
            "physical_layers", "recursions", "context_length",
            "artifact_type", "adapter", "adapter_sha256",
        ) if k in old}
        shutil.copyfile(root / CONFIG, dest / CONFIG)
        save_file({k: t.detach().contiguous() for k, t in model.state_dict().items()},
                  str(dest / WEIGHTS))
        meta["files"] = [_entry(dest / name) for name in (CONFIG, WEIGHTS)]
        meta["local_adaptation"] = dict(format=FORMAT, step=step,
                                         parent_weight_sha256=hub.sha256(root / WEIGHTS))
        (dest / MANIFEST).write_text(json.dumps(meta, indent=2) + "\n")
        state = dict(format=FORMAT, step=step, contract=contract, optimizer=optimizer.state_dict(),
                     manifest_sha256=hub.sha256(dest / MANIFEST), rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if contract["device"] == "cuda" else None)
        torch.save(state, dest / STATE)
        report = dict(contract=contract, step=step, updates=curve,
                      weight_sha256=meta["files"][1]["sha256"])
        (dest / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        dest.rename(output)
    return report


def train(source, examples, output, *, steps, length=128, lr=1e-5, device="cpu",
          offline=False, scope="all", resume=False, seed=42, save_every=0):
    """Warm start, or continue a trusted output of this command for more steps."""
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    if steps < 1 or not math.isfinite(lr) or lr <= 0 or scope not in ("all", "norms") or save_every < 0:
        raise ValueError("invalid steps, learning rate, trainable set or save interval")
    if resume and not Path(source).expanduser().is_dir():
        raise ValueError("--resume needs a local tala-run training output")
    torch.manual_seed(seed)
    root, model, blocks = prepare(source, device, offline, examples, length)
    model.train()
    for name, p in model.named_parameters():
        p.requires_grad_(scope == "all" or ("norm" in name and p.ndim == 1))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no parameters selected")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
    contract = dict(dataset_sha256=data_digest(blocks), blocks=len(blocks), block_size=length,
                    config_sha256=hub.sha256(root / CONFIG), lr=lr, seed=seed, scope=scope,
                    device=device, trainable_parameters=sum(p.numel() for p in params),
                    torch=str(torch.__version__), precision="FP32")
    offset = 0
    if resume:
        if not (root / STATE).is_file():
            raise ValueError("no training_state.pt here. Omit --resume to start a new optimizer.")
        state = torch.load(root / STATE, map_location="cpu", weights_only=True)
        if (state.get("format") != FORMAT or state.get("contract") != contract
                or state.get("manifest_sha256") != hub.sha256(root / MANIFEST)
                or type(state.get("step")) is not int or state["step"] < 1):
            raise ValueError("resume requires the same data, bundle, settings and runtime")
        offset = state["step"]
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    curve = []
    for i in range(offset, offset + steps):
        opt.zero_grad(set_to_none=True)
        loss, n = _loss(model, blocks[i % len(blocks)])
        mean = loss / n
        mean.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        curve.append(dict(step=i + 1, targets=n, nll=mean.item(), grad_norm=float(norm)))
        if save_every and (i + 1) % save_every == 0 and i + 1 < offset + steps:
            _save(output.with_name(f"{output.name}-step-{i + 1}"), root, model, opt, contract, i + 1, curve)
    opt.zero_grad(set_to_none=True)
    return _save(output, root, model, opt, contract, offset + steps, curve)
