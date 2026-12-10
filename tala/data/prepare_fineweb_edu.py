"""Stream GPT-2 tokenization and document-aware packing for FineWeb-Edu.

This is the public extraction of the data builder used by the original
training stack.  It writes sequence rows in their final deterministic
permutation, including the extra target token and document-start flags needed
to reconstruct segment IDs, reset positions, and the loss mask exactly.
"""

from __future__ import annotations

import array
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_parquet_documents(
    files: Iterable[Path], *, id_column: str = "id", text_column: str = "text",
    batch_rows: int = 1_024,
) -> Iterator[tuple[str, str]]:
    """Yield documents in lexicographic file order without loading a shard."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - optional data dependency
        raise RuntimeError("FineWeb-Edu preparation requires pyarrow") from error
    for path in sorted(Path(value) for value in files):
        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(
            batch_size=batch_rows, columns=[id_column, text_column]
        ):
            for row in batch.to_pylist():
                identifier, text = row.get(id_column), row.get(text_column)
                if identifier is not None and isinstance(text, str) and text:
                    yield str(identifier), text


def _write_uint16(handle, values: list[int]) -> None:
    encoded = array.array("H", values)
    if encoded.itemsize != 2:
        raise RuntimeError("uint16 has an unexpected item size")
    if os.sys.byteorder != "little":
        encoded.byteswap()
    handle.write(encoded.tobytes())


def prepare_fineweb_edu(
    *, input_files: list[Path], output_dir: Path, sequences: int,
    context_length: int = 4_096, shuffle_seed: int = 20_261_027,
    id_column: str = "id", text_column: str = "text", batch_rows: int = 1_024,
    split: str = "train",
) -> Path:
    """Create a validated schema-v2 manifest for one split.

    Input documents are tokenized with ``tiktoken:gpt2`` and terminated by the
    GPT-2 end-of-text token.  A source window starts every ``context_length``
    tokens and retains one additional shifted target token.  Rows are then
    materialized in one seeded permutation; the source-row IDs make the order
    auditable and bijective.
    """
    try:
        import tiktoken
    except ImportError as error:  # pragma: no cover - optional data dependency
        raise RuntimeError("FineWeb-Edu preparation requires tiktoken") from error
    if sequences <= 0 or context_length <= 0:
        raise ValueError("sequences and context_length must be positive")
    if split not in {"train", "dev"}:
        raise ValueError("split must be 'train' or 'dev'")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    partial = output_dir.with_name(output_dir.name + ".partial")
    partial.mkdir(parents=True)
    source_tokens = partial / "source.tokens.u16"
    source_starts = partial / "source.starts.u8"
    required_tokens = sequences * context_length + 1
    encoder = tiktoken.get_encoding("gpt2")
    documents = 0
    document_digest = hashlib.sha256()
    token_count = 0
    try:
        with source_tokens.open("wb", buffering=16 << 20) as tokens_handle, source_starts.open(
            "wb", buffering=16 << 20
        ) as starts_handle:
            for identifier, text in iter_parquet_documents(
                input_files, id_column=id_column, text_column=text_column,
                batch_rows=batch_rows,
            ):
                tokens = encoder.encode_ordinary(text)
                if not tokens:
                    continue
                values = tokens + [encoder.eot_token]
                remaining = required_tokens - token_count
                values = values[:remaining]
                if not values:
                    break
                _write_uint16(tokens_handle, values)
                starts_handle.write(bytes([1] + [0] * (len(values) - 1)))
                token_count += len(values)
                documents += 1
                document_digest.update(identifier.encode("utf-8") + b"\n")
                if token_count == required_tokens:
                    break
            tokens_handle.flush(); os.fsync(tokens_handle.fileno())
            starts_handle.flush(); os.fsync(starts_handle.fileno())
        if token_count != required_tokens:
            raise RuntimeError(
                f"input exhausted at {token_count:,} tokens; need {required_tokens:,}"
            )

        source_token_map = np.memmap(source_tokens, dtype="<u2", mode="r")
        source_start_map = np.memmap(source_starts, dtype="u1", mode="r")
        permutation = np.random.default_rng(shuffle_seed).permutation(sequences).astype(np.int64)
        token_path = partial / f"{split}.tokens.u16"
        start_path = partial / f"{split}.starts.u8"
        ids_path = partial / f"{split}.source_ids.npy"
        np.save(ids_path, permutation)
        width = context_length + 1
        token_rows = np.memmap(token_path, dtype="<u2", mode="w+", shape=(sequences, width))
        start_rows = np.memmap(start_path, dtype="u1", mode="w+", shape=(sequences, width))
        for physical, source in enumerate(permutation.tolist()):
            offset = source * context_length
            token_rows[physical] = source_token_map[offset:offset + width]
            start_rows[physical] = source_start_map[offset:offset + width]
        token_rows.flush(); start_rows.flush()
        del token_rows, start_rows, source_token_map, source_start_map

        manifest = {
            "schema_version": 2,
            "context_length": context_length,
            "tokenizer": "tiktoken:gpt2",
            "vocab_size": encoder.n_vocab,
            "eos_id": encoder.eot_token,
            "preparation": {
                "source_file_count": len(input_files),
                "documents_consumed": documents,
                "document_id_order_sha256": document_digest.hexdigest(),
                "shuffle_seed": shuffle_seed,
            },
            split: {
                "format": "physical_window_rows_v2",
                "sequences": sequences,
                "tokens": token_path.name,
                "document_starts": start_path.name,
                "source_sequence_ids": ids_path.name,
                "source_sequence_ids_sha256": sha256(ids_path),
                "tokens_sha256": sha256(token_path),
                "document_starts_sha256": sha256(start_path),
            },
        }
        manifest_path = partial / "dataset.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (partial / "READY").write_text(sha256(manifest_path) + "\n", encoding="utf-8")
        source_tokens.unlink(); source_starts.unlink()
        partial.rename(output_dir)
        return output_dir / "dataset.json"
    except Exception:
        # Keep the partial directory for inspection and explicit resume/cleanup.
        raise
