"""lm-evaluation-harness adapter extracted from the formal evaluation stack.

The public adapter uses strict release-checkpoint loading and the same GPT-2
tokenization, left-padded log-likelihood alignment, zero-shot request contract,
and greedy generation semantics as the formal runner.  Generation deliberately
uses a portable full-forward path; it makes no unverified claim about an
optimized incremental cache implementation.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..release import load_pretrained
from ..training.checkpoint import load_checkpoint
from ..training.runtime import build_training_model, load_model_config


def build_lm_eval_adapter(
    *, raw_config: dict[str, Any] | None = None, checkpoint: Path | None = None,
    release: Path | None = None, device: str = "cuda", batch_size: int = 8,
    backend: str = "flex",
):
    """Return a ``TemplateLM`` without importing optional eval deps at install."""
    try:
        import tiktoken
        from lm_eval import utils
        from lm_eval.api.model import TemplateLM
    except ImportError as error:  # pragma: no cover - optional evaluation dependency
        raise RuntimeError("install the 'evaluation' extra to run official tasks") from error

    if release is not None:
        if raw_config is not None or checkpoint is not None:
            raise ValueError("choose a model-only release or a trusted checkpoint and config")
        model = load_pretrained(release, backend=backend, device=device)
        model_config = model.config
    else:
        if raw_config is None or checkpoint is None:
            raise ValueError("a trusted checkpoint requires its config")
        model_config, looped = load_model_config(raw_config, backend=backend)
        payload = load_checkpoint(checkpoint, map_location="cpu")
        model = build_training_model(model_config, looped)
        model.load_state_dict(payload["model"], strict=True)
        model.to(device).eval()

    class ReleaseLM(TemplateLM):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self._device = torch.device(device)
            self.batch_size = int(batch_size)
            self.max_length = int(model_config.context_length)
            self.max_gen_toks = 128
            self.tokenizer = tiktoken.get_encoding("gpt2")

        @property
        def device(self):
            return self._device

        @property
        def eot_token_id(self) -> int:
            return self.tokenizer.eot_token

        @property
        def tokenizer_name(self) -> str:
            return "tiktoken:gpt2"

        def tok_encode(self, string: str, add_special_tokens=None, **kwargs) -> list[int]:
            del add_special_tokens, kwargs
            return self.tokenizer.encode(string, allowed_special={"<|endoftext|>"})

        def tok_decode(self, tokens: Iterable[int]) -> str:
            return self.tokenizer.decode(list(tokens))

        def _autocast(self):
            if self._device.type == "cuda":
                return torch.autocast("cuda", dtype=torch.bfloat16)
            return contextlib.nullcontext()

        def _forward_batch(self, rows: list[list[int]]) -> tuple[Tensor, list[int]]:
            lengths = [len(row) for row in rows]
            width = max(lengths)
            ids = torch.full(
                (len(rows), width), self.eot_token_id,
                dtype=torch.long, device=self._device,
            )
            segments = torch.full_like(ids, -1)
            positions = torch.zeros_like(ids)
            for index, row in enumerate(rows):
                start = width - len(row)
                ids[index, start:] = torch.tensor(row, device=self._device)
                segments[index, start:] = 0
                positions[index, start:] = torch.arange(len(row), device=self._device)
            with torch.inference_mode(), self._autocast():
                logits = self.model(ids, segments, positions)
            return logits.float(), lengths

        def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, **kwargs):
            del disable_tqdm, kwargs
            prepared = []
            for cache_key, context, continuation in requests:
                if not continuation:
                    raise ValueError("empty continuation")
                combined = (context + continuation)[-(self.max_length + 1):]
                inputs, targets = combined[:-1], combined[1:]
                start = len(targets) - len(continuation)
                if start < 0:
                    raise RuntimeError("continuation alignment underflow")
                prepared.append((cache_key, inputs, targets, start))
            results = []
            for offset in range(0, len(prepared), self.batch_size):
                batch = prepared[offset:offset + self.batch_size]
                logits, lengths = self._forward_batch([row[1] for row in batch])
                padded = logits.shape[1]
                for local, (item, actual) in enumerate(zip(batch, lengths, strict=True)):
                    cache_key, _inputs, targets, start = item
                    left = padded - actual
                    selected = logits[local, left + start:left + actual]
                    target = torch.tensor(targets[start:], device=self._device)
                    log_probs = F.log_softmax(selected, dim=-1)
                    score = float(
                        log_probs.gather(-1, target[:, None])
                        .sum(dtype=torch.float64)
                        .item()
                    )
                    answer = (score, bool(torch.equal(selected.argmax(-1), target)))
                    results.append(answer)
                    self.cache_hook.add_partial("loglikelihood", cache_key, answer)
            return results

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            del disable_tqdm
            results = []
            for request in requests:
                (text,) = request.args
                windows = map(utils.make_disjoint_window, utils.get_rolling_token_windows(
                    token_list=self.tok_encode(text), prefix_token=self.eot_token_id,
                    max_seq_len=self.max_length, context_len=1,
                ))
                results.append(sum(
                    self._loglikelihood_tokens([((None, None), context, continuation)])[0][0]
                    for context, continuation in windows
                ))
            return results

        def generate_until(self, requests, disable_tqdm: bool = False):
            del disable_tqdm
            results = []
            for request in requests:
                context, options = request.args
                until = options.get("until", [])
                until = [until] if isinstance(until, str) else list(until)
                max_new = int(options.get("max_gen_toks", self.max_gen_toks))
                prompt = self.tok_encode(context)
                if not prompt:
                    prompt = [self.eot_token_id]
                if len(prompt) + max_new > self.max_length:
                    raise ValueError("prompt plus generation exceeds the configured context")
                generated: list[int] = []
                text = ""
                for _ in range(max_new):
                    logits, _ = self._forward_batch([prompt + generated])
                    token = int(logits[0, -1].argmax())
                    if token == self.eot_token_id:
                        break
                    generated.append(token)
                    text = self.tok_decode(generated)
                    stops = [text.find(stop) for stop in until if stop and stop in text]
                    if stops:
                        text = text[:min(stops)]
                        break
                results.append(text)
                self.cache_hook.add_partial("generate_until", request.args, text)
            return results

    return ReleaseLM()
