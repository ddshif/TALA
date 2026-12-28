"""Cross-check model cards against the configurations in a source checkout."""
import json
from pathlib import Path

import torch

from . import hub
from .training.runtime import dry_run


def audit(name="all", root="."):
    rows = [r for r in hub.catalog() if r["status"] == "released"] if name == "all" else [hub.resolve(name)]
    results = []
    for row in rows:
        hub.validate(row)
        cfg = hub.resolve(row["parent"]) if row["stage"] == "sft" else row
        path = Path(root) / cfg["config_path"]
        if not path.is_file():
            raise ValueError(f"run from the GitHub checkout or set --root. Missing {path}")
        if hub.sha256(path) != cfg["config_digest"]:
            raise ValueError(f"recipe SHA-256 mismatch: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if row["family"] == "discovery":
            from .models.softbank import SoftBank
            model = raw["model"].copy()
            model["loops"] = model["recursions"]
            with torch.device("meta"):
                net = SoftBank(model)
            count = sum(p.numel() for p in net.parameters())
            kind = "gate diagnostic (model only)"
        else:
            count = dry_run(raw=raw, backend="reference", initialization_artifact_root=None)["parameter_count"]
            kind = {"sft": "parent architecture only", "continuation": "requires full-state parent"}.get(
                row["stage"], "pretraining")
        if count != row["parameters"]:
            raise ValueError(f"parameter count mismatch: {row['id']}")
        results.append(dict(id=row["id"], kind=kind, refs=row["paper_refs"], step=row["recipe_step"],
                            positions=row["positions"], parameters=count, parent=row["parent"],
                            path=cfg["config_path"], sha256=cfg["config_digest"]))
    return dict(checked=len(results), models=results)
