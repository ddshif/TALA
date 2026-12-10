"""Demonstrate shape-cache behavior on the public FlexAttention entry point."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import warnings

import torch
from torch._dynamo.utils import counters
from torch.nn.attention.flex_attention import create_block_mask

import tala.models.components as components
from tala.inference_compiler import compiled_flex_attention


SHAPES = [(1, 64, 64), (1, 64, 128), (1, 128, 128), (1, 128, 256),
          (1, 192, 192), (1, 192, 384), (2, 128, 128), (1, 256, 256),
          (1, 256, 512), (2, 192, 384), (1, 320, 640)]


def guard(batch, _, query, key):
    return key <= query


def overlapping_guard(batch, _, query, key):
    is_local = key >= query_length
    index = key - is_local * query_length
    return (index <= query) & (~is_local | (index > query - 64))


def run(args):
    global query_length
    torch.manual_seed(20261208)
    rows = []
    flex = compiled_flex_attention if args.buckets else components._compiled_flex_attention
    for batch, query_length, length in SHAPES:
        mask_function = guard if query_length == length else overlapping_guard
        mask = create_block_mask(mask_function, B=batch, H=None, Q_LEN=query_length,
                                 KV_LEN=length, device="cuda")
        q = torch.randn(batch, 2, query_length, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(batch, 2, length, 128, dtype=q.dtype, device=q.device)
        v = k[..., :64].contiguous()
        before = Counter(counters["stats"])
        row = dict(batch=batch, query_length=query_length, kv_length=length)
        try:
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter("always")
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = flex(q, k, v, block_mask=mask, scale=96**-.5)
                torch.cuda.synchronize()
                row["first_seconds"] = time.perf_counter()-start
                start = time.perf_counter()
                out = flex(q, k, v, block_mask=mask, scale=96**-.5)
                torch.cuda.synchronize()
                row["cached_seconds"] = time.perf_counter()-start
                row["finite"] = bool(out.isfinite().all())
            row["warnings"] = [str(w.message) for w in emitted]
            row["unique_graph_delta"] = counters["stats"]["unique_graphs"]-before["unique_graphs"]
        except (RuntimeError, torch._dynamo.exc.TorchDynamoException) as err:
            row["error"] = repr(err)
        rows.append(row)
        args.output.write_text(json.dumps(dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                                               rows=rows, dynamo={k:dict(v) for k,v in counters.items()}),
                                          indent=2, default=str)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--buckets", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this regression requires CUDA")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        run(args)
    if args.buckets:
        result = json.loads(args.output.read_text())
        if not all(
            row.get("finite") and row.get("unique_graph_delta") == 1
            and not any("unfused" in warning.lower() or "recompile_limit" in warning.lower()
                        for warning in row.get("warnings", []))
            for row in result["rows"]
        ):
            raise SystemExit("shape-isolated FlexAttention regression failed")
