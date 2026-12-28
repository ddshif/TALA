from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..accounting.resources import summarize
from ..baseline_config import BaselineConfig
from ..config import TALAConfig
from ..training.runtime import build_training_model, load_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count TALA parameters and logical persistent KV")
    parser.add_argument("config", type=Path, help="tiny or resolved paper JSON configuration")
    parser.add_argument("--context", type=int, default=None, help="context used to amortize fixed local windows")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    if "science" in raw or "resolved_runtime" in raw or "model" in raw or isinstance(raw.get("architecture"), dict):
        cfg, looped = load_model_config(raw, backend="reference")
    else:
        if raw.get("architecture") in {"vanilla_lt", "lt_mla", "lpt_mla", "lpt_mla_swa"}:
            cfg = BaselineConfig.from_dict(raw)
        else:
            cfg = TALAConfig.from_dict(raw)
        looped = True
    if isinstance(cfg, (TALAConfig, BaselineConfig)):
        payload = summarize(cfg, context_length=args.context).to_dict()
    else:
        with torch.device("meta"):
            model = build_training_model(cfg, looped)
        payload = {
            "architecture": getattr(cfg, "mode", type(cfg).__name__),
            "unique_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "kv_bytes_per_token_model": None,
            "kv_bytes_per_token_per_physical_layer": None,
            "note": "logical-KV accounting for this specialized non-loop variant is config-specific",
        }
        width = None
        if cfg.mode == "clla_share2" and cfg.num_layers % 2 == 0:
            width = (cfg.num_layers // 2) * cfg.rank
        elif cfg.mode == "mla_by_layer":
            width = sum(cfg.layer_ranks)
        elif cfg.mode == "mla":
            width = cfg.num_layers * cfg.mla_rank
        elif cfg.mode in {"gall_mla", "gall_mla_no_l1_stage"}:
            width = cfg.base_rank + (cfg.num_layers - cfg.stage_start_layer + 1) * cfg.stage_rank
        if width is not None:
            whole = 2 * (width + cfg.num_layers * cfg.position_dim)
            payload.pop("note")
            payload.update(kv_bytes_per_token_model=whole,
                           kv_bytes_per_token_per_physical_layer=whole / cfg.num_layers, scalar_bytes=2)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
