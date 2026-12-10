from __future__ import annotations

import importlib.metadata
import json

import numpy as np
import pytest

from tala.data.prepare_fineweb_edu import sha256
from tala.data.prepare_ultrachat_sft import CONTEXT, EOS, prepare_ultrachat_sft


def test_ultrachat_packing_masks_prompt_and_cross_conversation_tokens(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    tiktoken = pytest.importorskip("tiktoken")
    if importlib.metadata.version("tiktoken") != "0.12.0":
        pytest.skip("the paper's SFT data preparation uses tiktoken 0.12.0")

    snapshot = tmp_path / "snapshot"
    data = snapshot / "data"
    data.mkdir(parents=True)
    answer = "Here is the assistant's answer to the test question."

    def write_row(file_name, prompt_id):
        messages = [
            {"role": "user", "content": f"Please provide a useful example about {prompt_id}."},
            {"role": "assistant", "content": answer},
        ]
        pq.write_table(pa.Table.from_pylist([{"prompt_id": prompt_id, "messages": messages}]),
                       data / file_name)

    for part, prompt_id in enumerate(("clocks", "meters", "rivers")):
        write_row(f"train_sft-{part:05d}-of-00003.parquet", prompt_id)
    write_row("test_sft-00000-of-00001.parquet", "bridges")

    output = tmp_path / "packed"
    manifest_path = prepare_ultrachat_sft(snapshot, output, train_rows=1, dev_rows=1)
    manifest = json.loads(manifest_path.read_text())
    ready = json.loads((output / "READY.json").read_text())
    assert ready["manifest_sha256"] == sha256(manifest_path)
    assert manifest["row_scope"] == "prefix"
    assert manifest["train"]["statistics"]["rows"] == 1
    assert manifest["train"]["statistics"]["unique_conversations"] == 3
    arrays = {}
    for key, receipt in manifest["train"]["files"].items():
        path = output / "TRAIN" / receipt["path"]
        assert sha256(path) == receipt["sha256"]
        arrays[key] = np.load(path)[0]

    tokenizer = tiktoken.get_encoding("gpt2")
    mask = arrays["loss_mask"].astype(bool)
    assert arrays["targets"][mask].tolist() == 3 * (tokenizer.encode(answer) + [EOS])
    assert arrays["input_ids"].size == CONTEXT
    starts = np.flatnonzero(np.diff(np.r_[-1, arrays["segment_ids"]]) > 0)
    assert starts.size == 3
    assert np.all(arrays["position_ids"][starts] == 0)
    assert not np.any(mask[starts[1:] - 1])
    assert not np.any(mask[arrays["segment_ids"] < 0])

    with pytest.raises(FileExistsError):
        prepare_ultrachat_sft(snapshot, output, train_rows=1, dev_rows=1)
