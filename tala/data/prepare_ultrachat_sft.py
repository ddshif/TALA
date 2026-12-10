"""Prepare the 4,096-token UltraChat stream with assistant-only supervision."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .prepare_fineweb_edu import sha256


CONTEXT = 4096
RAW_WIDTH = CONTEXT + 1
TRAIN_ROWS = 24_416
DEV_ROWS = 128
SEED = 20_261_207
EOS = 50_256
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
FORBIDDEN = (
    "needle in a haystack", "niah_", "ruler benchmark", "helmet benchmark",
    "json_kv", "kilt_nq", "kilt_triviaqa", "kilt_popqa",
)


@dataclasses.dataclass
class Example:
    prompt_id: str
    digest: str
    tokens: np.ndarray
    supervised: np.ndarray
    assistant_turns: int


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, allowed_special=set(), disallowed_special=())


def likely_english(text: str) -> bool:
    alphabetic = [ch for ch in text if ch.isalpha()]
    if len(alphabetic) < 32:
        return False
    ascii_letters = sum(ch.isascii() for ch in alphabetic)
    return ascii_letters / len(alphabetic) >= 0.80


def normalized_digest(messages: list[dict[str, Any]]) -> str:
    normalized = [
        {"role": str(item.get("role", "")).strip().lower(),
         "content": " ".join(str(item.get("content", "")).split())}
        for item in messages
    ]
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def render(tokenizer, prompt_id: str, messages: list[dict[str, Any]]) -> tuple[Example | None, str]:
    if len(messages) < 2 or len(messages) % 2:
        return None, "role_or_turn_count"
    text = "\n".join(str(item.get("content", "")) for item in messages)
    folded = text.casefold()
    if any(term in folded for term in FORBIDDEN):
        return None, "benchmark_pattern"
    if not likely_english(text):
        return None, "not_general_english"
    tokens: list[int] = []
    supervised: list[int] = []
    assistant_turns = 0
    for index, item in enumerate(messages):
        role = str(item.get("role", "")).strip().lower()
        expected = "user" if index % 2 == 0 else "assistant"
        content = str(item.get("content", "")).strip()
        if role != expected or not content:
            return None, "role_or_empty"
        if role == "user":
            piece = encode(tokenizer, "User:\n" + content + "\n\n")
            tokens.extend(piece)
            supervised.extend([0] * len(piece))
        else:
            header = encode(tokenizer, "Assistant:\n")
            answer = encode(tokenizer, content)
            if not answer:
                return None, "empty_answer_tokens"
            tokens.extend(header)
            supervised.extend([0] * len(header))
            tokens.extend(answer)
            supervised.extend([1] * len(answer))
            tokens.append(EOS)
            supervised.append(1)
            assistant_turns += 1
    if len(tokens) < 4 or len(tokens) > RAW_WIDTH:
        return None, "over_context_or_too_short"
    if max(tokens) >= 50_257 or min(tokens) < 0:
        raise RuntimeError("GPT-2 token range violation")
    return Example(
        prompt_id=str(prompt_id), digest=normalized_digest(messages),
        tokens=np.asarray(tokens, dtype=np.uint16),
        supervised=np.asarray(supervised, dtype=np.uint8),
        assistant_turns=assistant_turns,
    ), "accepted"


def read_examples(paths: list[Path], tokenizer) -> tuple[list[Example], dict[str, int]]:
    import pyarrow.parquet as pq

    examples: list[Example] = []
    counts: collections.Counter[str] = collections.Counter()
    seen_prompt: set[str] = set()
    seen_digest: set[str] = set()
    for path in sorted(paths):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256, columns=["prompt_id", "messages"]):
            for prompt_id, messages in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                pid = str(prompt_id)
                if pid in seen_prompt:
                    counts["duplicate_prompt_id"] += 1
                    continue
                seen_prompt.add(pid)
                example, reason = render(tokenizer, pid, messages)
                counts[reason] += 1
                if example is None:
                    continue
                if example.digest in seen_digest:
                    counts["duplicate_conversation"] += 1
                    continue
                seen_digest.add(example.digest)
                examples.append(example)
    examples.sort(key=lambda item: hashlib.sha256(f"{SEED}:{item.prompt_id}:{item.digest}".encode()).hexdigest())
    return examples, dict(sorted(counts.items()))


def allocate(root: Path, rows: int) -> dict[str, np.memmap]:
    root.mkdir(parents=True, exist_ok=False)
    specs = {
        "input_ids": np.uint16, "targets": np.uint16,
        "segment_ids": np.int16, "position_ids": np.uint16,
        "loss_mask": np.uint8,
    }
    return {
        name: np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=dtype, shape=(rows, CONTEXT))
        for name, dtype in specs.items()
    }


def initialize_row(arrays: dict[str, np.memmap], row: int) -> None:
    arrays["input_ids"][row].fill(EOS)
    arrays["targets"][row].fill(EOS)
    arrays["segment_ids"][row].fill(-1)
    arrays["position_ids"][row].fill(0)
    arrays["loss_mask"][row].fill(0)


def pack_unique(examples: list[Example], root: Path, rows: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arrays = allocate(root, rows)
    metadata: list[dict[str, Any]] = []
    iterator = iter(examples)
    pending: Example | None = None
    used: set[str] = set()
    lengths: list[int] = []
    total_nonpadding = total_supervised = total_turns = 0
    for row in range(rows):
        initialize_row(arrays, row)
        raw_tokens = np.full(RAW_WIDTH, EOS, dtype=np.uint16)
        raw_segments = np.full(RAW_WIDTH, -1, dtype=np.int16)
        raw_positions = np.zeros(RAW_WIDTH, dtype=np.uint16)
        raw_supervised = np.zeros(RAW_WIDTH, dtype=np.uint8)
        offset = 0
        segment = 0
        while True:
            item = pending
            if item is None:
                item = next(iterator, None)
                if item is None:
                    break
            if item.digest in used:
                raise RuntimeError("SFT pack attempted to reuse a conversation")
            length = len(item.tokens)
            if offset and offset + length > RAW_WIDTH:
                pending = item
                break
            pending = None
            if length > RAW_WIDTH:
                raise RuntimeError("eligible conversation exceeds physical width")
            end = offset + length
            raw_tokens[offset:end] = item.tokens
            raw_segments[offset:end] = segment
            raw_positions[offset:end] = np.arange(length, dtype=np.uint16)
            raw_supervised[offset:end] = item.supervised
            metadata.append({
                "row": row, "segment": segment, "prompt_id": item.prompt_id,
                "conversation_sha256": item.digest, "start": offset, "end": end,
                "serialized_tokens": length, "assistant_turns": item.assistant_turns,
                "supervised_tokens_before_shift": int(item.supervised.sum()),
            })
            used.add(item.digest)
            lengths.append(length)
            total_turns += item.assistant_turns
            offset = end
            segment += 1
            if offset == RAW_WIDTH:
                break
        if segment == 0:
            raise RuntimeError(f"eligible UltraChat data exhausted at row {row}")
        same = (raw_segments[:-1] >= 0) & (raw_segments[:-1] == raw_segments[1:])
        arrays["input_ids"][row] = raw_tokens[:-1]
        arrays["targets"][row] = raw_tokens[1:]
        arrays["segment_ids"][row] = raw_segments[:-1]
        arrays["position_ids"][row] = raw_positions[:-1]
        arrays["loss_mask"][row] = raw_supervised[1:] * same
        valid = int((raw_segments[:-1] >= 0).sum())
        supervised = int(arrays["loss_mask"][row].sum())
        if supervised == 0:
            raise RuntimeError(f"row {row} has no supervised assistant tokens")
        total_nonpadding += valid
        total_supervised += supervised
    for value in arrays.values():
        value.flush()
    statistics = {
        "rows": rows,
        "processed_positions": rows * CONTEXT,
        "nonpadding_positions": total_nonpadding,
        "padding_positions": rows * CONTEXT - total_nonpadding,
        "padding_ratio": (rows * CONTEXT - total_nonpadding) / (rows * CONTEXT),
        "supervised_response_targets": total_supervised,
        "supervised_fraction_of_processed": total_supervised / (rows * CONTEXT),
        "unique_conversations": len(used),
        "assistant_turns": total_turns,
        "serialized_length_p10_p50_p90_p99": [float(v) for v in np.quantile(lengths, [.1, .5, .9, .99])],
    }
    return metadata, statistics


def file_receipts(root: Path) -> dict[str, Any]:
    result = {}
    for name in ("input_ids", "targets", "segment_ids", "position_ids", "loss_mask"):
        path = root / f"{name}.npy"
        array = np.load(path, mmap_mode="r")
        result[name] = {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path),
                        "shape": list(array.shape), "dtype": str(array.dtype)}
    return result


def save_metadata(root: Path, metadata: list[dict[str, Any]]) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = root / "samples.parquet"
    pq.write_table(pa.Table.from_pylist(metadata), path, compression="zstd")
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def source_receipts(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [{"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(paths)]


def prepare_ultrachat_sft(
    raw_root: Path,
    output_dir: Path,
    *,
    train_rows: int = TRAIN_ROWS,
    dev_rows: int = DEV_ROWS,
) -> Path:
    """Pack a local copy of UltraChat and publish its manifest after both splits finish."""
    import tiktoken

    if not (1 <= train_rows <= TRAIN_ROWS and 1 <= dev_rows <= DEV_ROWS):
        raise ValueError(f"train rows must be in [1, {TRAIN_ROWS}] and dev rows in [1, {DEV_ROWS}]")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    partial = output_dir.with_name(output_dir.name + ".partial")
    train_paths = sorted((raw_root / "data").glob("train_sft-*.parquet"))
    test_paths = sorted((raw_root / "data").glob("test_sft-*.parquet"))
    if len(train_paths) != 3 or len(test_paths) != 1:
        raise FileNotFoundError("UltraChat train_sft/test_sft inventory mismatch")
    version = importlib.metadata.version("tiktoken")
    if version != "0.12.0":
        raise RuntimeError(f"expected tiktoken 0.12.0, got {version}")
    tokenizer = tiktoken.get_encoding("gpt2")
    if tokenizer.eot_token != EOS or tokenizer.n_vocab != 50_257:
        raise RuntimeError("GPT-2 tokenizer identity mismatch")
    partial.mkdir(parents=True, exist_ok=False)
    train, train_filter = read_examples(train_paths, tokenizer)
    dev, dev_filter = read_examples(test_paths, tokenizer)
    train_root = partial / "TRAIN"
    dev_root = partial / "DEV"
    train_meta, train_stats = pack_unique(train, train_root, train_rows)
    dev_meta, dev_stats = pack_unique(dev, dev_root, dev_rows)
    train_samples = save_metadata(train_root, train_meta)
    dev_samples = save_metadata(dev_root, dev_meta)
    train_ids = {item["prompt_id"] for item in train_meta}
    dev_ids = {item["prompt_id"] for item in dev_meta}
    if train_ids & dev_ids:
        raise RuntimeError("UltraChat train/test prompt ID overlap")
    manifest = {
        "schema": "E79_ULTRACHAT_SFT_100M_V1",
        "row_scope": "full" if (train_rows, dev_rows) == (TRAIN_ROWS, DEV_ROWS) else "prefix",
        "source": {"dataset": "HuggingFaceH4/ultrachat_200k", "revision": ULTRACHAT_REVISION,
                   "train_sft": source_receipts(train_paths), "test_sft": source_receipts(test_paths)},
        "tokenizer": "tiktoken==0.12.0:gpt2", "vocab_size": 50_257, "eos_id": EOS,
        "seed": SEED, "context_length": CONTEXT,
        "renderer": "User:\\n{user}\\n\\nAssistant:\\n{assistant}<EOS>; repeated for all turns",
        "objective": "assistant answer content and terminating EOS only; headers, user text, padding masked",
        "segment_semantics": "each conversation is an independent causal segment with position reset",
        "forbidden_patterns": list(FORBIDDEN),
        "train": {"path": "TRAIN", "files": file_receipts(train_root), "samples": train_samples,
                  "statistics": train_stats, "filter_counts": train_filter},
        "dev": {"path": "DEV", "files": file_receipts(dev_root), "samples": dev_samples,
                "statistics": dev_stats, "filter_counts": dev_filter},
        "train_dev_prompt_id_overlap": 0,
        "no_repeated_train_conversation": True,
        "contains_retrieval_training_data": False,
    }
    manifest_path = partial / "SFT_DATA_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ready = {
        "status": "PREPARED",
        "manifest": "SFT_DATA_MANIFEST.json",
        "manifest_sha256": sha256(manifest_path),
        "train_rows": train_rows,
        "train_processed_positions": train_rows * CONTEXT,
        "dev_rows": dev_rows,
    }
    (partial / "READY.json").write_text(json.dumps(ready, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.rename(output_dir)
    return output_dir / manifest_path.name
