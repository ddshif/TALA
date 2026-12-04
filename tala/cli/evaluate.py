"""Token-weighted packed-document validation for public checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
from collections import defaultdict
from pathlib import Path

if "LOCAL_RANK" in os.environ:
    _cache_key = f"tala-{socket.gethostname()}-rank{os.environ['LOCAL_RANK']}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/{_cache_key}/inductor"
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/{_cache_key}/triton"

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..data.packed import ShuffledPackedTokenStream
from ..release import load_pretrained
from ..training.checkpoint import load_checkpoint
from ..training.runtime import build_training_model, load_model_config


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="trusted training .pt file")
    source.add_argument("--release", type=Path, help="verified model-only bundle directory")
    parser.add_argument("--config", type=Path, help="required with --checkpoint")
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("reference", "sdpa", "flex"), default="flex")
    parser.add_argument("--split", default="validation_shuffled_heldout_v2")
    parser.add_argument("--sequence-start", type=int, default=65)
    parser.add_argument("--sequence-end", type=int, default=321)
    args = parser.parse_args()
    if (args.config is not None) != (args.checkpoint is not None):
        parser.error("--config is required with --checkpoint and is built into --release")

    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1")); local = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    torch.cuda.set_device(local); device = torch.device("cuda", local)
    if distributed: dist.init_process_group("nccl", device_id=device)
    if args.release is not None:
        model = load_pretrained(args.release, backend=args.backend, device=device)
    else:
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        config, looped = load_model_config(raw, backend=args.backend)
        payload = load_checkpoint(args.checkpoint, map_location="cpu")
        model = build_training_model(config, looped)
        model.load_state_dict(payload["model"], strict=True)
        model.to(device).eval()
    stream = ShuffledPackedTokenStream(args.data_manifest, args.split)
    if stream.format != "contiguous_stream_v1": raise ValueError("document aggregation requires contiguous_stream_v1")
    target_ids = np.asarray(stream.starts, dtype=np.int64).cumsum() - 1
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    documents = defaultdict(lambda: [0.0, 0])
    for sequence in range(args.sequence_start + rank, min(args.sequence_end, len(stream)), world):
        cpu = stream.batch([sequence]); batch = {key: value.to(device, non_blocking=True) for key, value in cpu.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch["input_ids"], batch["segment_ids"], batch["position_ids"])
        losses = F.cross_entropy(logits.float().flatten(0, 1), batch["targets"].flatten(), reduction="none").view_as(batch["targets"])
        mask = batch["loss_mask"].bool(); totals[0] += losses[mask].sum().double(); totals[1] += mask.sum()
        offset = sequence * stream.context; ids = target_ids[offset + 1:offset + stream.context + 1]
        row_loss = losses[0].cpu().numpy(); valid = mask[0].cpu().numpy().astype(bool)
        for position in np.nonzero(valid)[0].tolist():
            document = int(ids[position]); documents[document][0] += float(row_loss[position]); documents[document][1] += 1
    if distributed: dist.all_reduce(totals)
    gathered = [None] * world
    if distributed: dist.all_gather_object(gathered, dict(documents))
    else: gathered[0] = dict(documents)
    if rank == 0:
        merged = defaultdict(lambda: [0.0, 0])
        for part in gathered:
            for document, values in part.items():
                merged[int(document)][0] += float(values[0]); merged[int(document)][1] += int(values[1])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "per_document.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle); writer.writerow(("document_id", "nll_sum", "valid_targets", "nll"))
            for document, values in sorted(merged.items()): writer.writerow((document, values[0], values[1], values[0] / values[1]))
        nll = float(totals[0] / totals[1])
        summary = {"status": "COMPLETE", "split": args.split, "sequence_range": [args.sequence_start, args.sequence_end], "documents": len(merged), "valid_targets": int(totals[1]), "nll_sum": float(totals[0]), "nll": nll, "ppl": math.exp(nll), "precision": "BF16 forward; FP32 token NLL; FP64 aggregation"}
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
    if distributed: dist.destroy_process_group()


if __name__ == "__main__":
    main()
