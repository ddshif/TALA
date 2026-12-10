"""Load model-only TALA paper releases and run greedy inference."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import torch
from torch import Tensor, nn

from .training.runtime import build_training_model, load_model_config


_RELEASE_FILES = ("release_manifest.json", "resolved_config.json", "model.safetensors")
_RELEASE_PAPERS = {"arXiv:2611.39694v1", "arXiv:2611.39694v2"}


def _verify_files(root: Path, manifest: dict) -> None:
    files = manifest["files"]
    entries = {entry["path"]: entry for entry in files}
    if len(entries) != len(files):
        raise ValueError("release manifest contains duplicate file paths")
    for path in _RELEASE_FILES[1:]:
        if path not in entries:
            raise ValueError(f"release manifest does not list {path}")
        entry = entries[path]
        target = root / path
        if target.stat().st_size != entry["bytes"]:
            raise ValueError(f"size mismatch for {path}")
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def load_pretrained(
    source: str | Path,
    *,
    revision: str | None = None,
    backend: str = "reference",
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load a local model directory or a public Hugging Face commit.

    Each bundle uses a single safetensors file with exactly the canonical
    state-dict keys of the public architecture. Hub access is anonymous.
    """
    try:
        from safetensors.torch import load_file
    except ImportError as error:
        raise RuntimeError("install the 'release' extra") from error

    root = Path(source)
    if revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision must be a full Hugging Face commit SHA")
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            repo_id=str(source), revision=revision, allow_patterns=list(_RELEASE_FILES),
            token=False,
        ))
    manifest = json.loads((root / _RELEASE_FILES[0]).read_text(encoding="utf-8"))
    if manifest["paper"] not in _RELEASE_PAPERS or manifest["config_file"] != _RELEASE_FILES[1]:
        raise ValueError("unsupported TALA release contract")
    _verify_files(root, manifest)
    raw = json.loads((root / _RELEASE_FILES[1]).read_text(encoding="utf-8"))
    config, looped = load_model_config(raw, backend=backend)
    model = build_training_model(config, looped)
    identity = (
        sum(param.numel() for param in model.parameters()),
        config.num_layers, config.recursions if looped else 1, config.context_length,
    )
    if identity != tuple(manifest[key] for key in (
        "unique_parameters", "physical_layers", "recursions", "context_length",
    )):
        raise ValueError("release manifest architecture disagrees with the resolved config")

    state = load_file(root / _RELEASE_FILES[2], device="cpu")
    floating_types = {
        str(tensor.dtype).removeprefix("torch.")
        for tensor in state.values() if tensor.is_floating_point()
    }
    if floating_types != {manifest["weight_dtype"]}:
        raise ValueError(f"checkpoint dtype differs from manifest: {sorted(floating_types)}")
    for name, expected in model.state_dict().items():
        if name not in state:
            continue  # strict load reports missing keys
        tensor = state[name]
        if expected.is_floating_point() != tensor.is_floating_point() or (
            not expected.is_floating_point() and tensor.dtype != expected.dtype
        ):
            raise ValueError(f"checkpoint dtype differs from model for {name}")
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()


@torch.inference_mode()
def generate_reference(
    model: nn.Module,
    input_ids: Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> Tensor:
    """Return new tokens for one prompt using greedy full-prefix recomputation."""
    if input_ids.ndim != 1 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
        raise ValueError("input_ids must be a nonempty one-dimensional int64 tensor")
    if max_new_tokens < 0 or input_ids.numel() + max_new_tokens > model.config.context_length:
        raise ValueError("prompt and requested continuation must fit the configured context")
    if model.training:
        raise ValueError("call eval() before reference generation")
    input_ids = input_ids.to(next(model.parameters()).device)
    prefix = input_ids.unsqueeze(0)
    for _ in range(max_new_tokens):
        positions = torch.arange(prefix.shape[1], device=prefix.device).unsqueeze(0)
        logits = model(prefix, torch.zeros_like(prefix), positions)
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        prefix = torch.cat((prefix, token), dim=-1)
        if eos_token_id is not None and int(token.item()) == eos_token_id:
            break
    return prefix[0, input_ids.numel():]


@torch.inference_mode()
def generate_cached(
    model: nn.Module,
    input_ids: Tensor,
    *,
    max_new_tokens: int,
    backend: str,
    eos_token_id: int | None = None,
    capture: bool = False,
) -> Tensor:
    """Return new tokens for one prompt while retaining the model's cache."""
    from .inference import Inference

    if input_ids.ndim != 1 or not input_ids.numel() or input_ids.dtype != torch.long:
        raise ValueError("input_ids must be a nonempty one-dimensional int64 tensor")
    capacity = input_ids.numel()+max_new_tokens
    if max_new_tokens<0 or capacity>model.config.context_length:
        raise ValueError("prompt and continuation must fit the configured context")
    ids = input_ids.to(model.embedding.weight.device)[None]
    if not max_new_tokens:
        return ids[0,:0]
    decoder = Inference(model,backend=backend,
                        flash_prefill=ids.is_cuda and model.embedding.weight.dtype==torch.bfloat16)
    logits,cache = decoder.prefill(ids,capacity=model.config.context_length if capture else capacity)
    if cache.compact_fallback_reason is not None:
        warnings.warn(f"{backend} cache path {cache.compact_base_path}: {cache.compact_fallback_reason}",
                      RuntimeWarning, stacklevel=2)
    runner = None
    generated = []
    for index in range(max_new_tokens):
        token = logits.argmax(-1,keepdim=True)
        generated.append(token)
        if index+1==max_new_tokens or (eos_token_id is not None and int(token)==eos_token_id):
            break
        if capture and runner is None:
            from .inference_graph import CapturedDecode
            runner = CapturedDecode(decoder,cache,token)
        logits = runner.decode(token) if runner is not None else decoder.decode(token,cache)
    return torch.cat(generated,dim=1)[0]
