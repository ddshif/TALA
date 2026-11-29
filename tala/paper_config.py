"""Result-independent loaders for sanitized paper configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import nn

from .baseline_config import BaselineConfig
from .config import TALAConfig
from .models.baseline_transformer import build_baseline_model
from .models.loop_transformer import build_model
from .models.variants.nonloop import (
    VERIFIED_MODES,
    NonLoopConfig,
    build_nonloop_model,
)
from .models.variants.strong_kv import (
    VERIFIED_STRONG_KV_MODES,
    StrongKVConfig,
    build_strong_kv_model,
)


LoopPaperModelConfig = TALAConfig | BaselineConfig
PaperModelConfig = LoopPaperModelConfig | NonLoopConfig | StrongKVConfig


def _paper_model(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return normalized model fields and its architecture specification."""
    if isinstance(raw.get("science"), dict):
        science = raw["science"]
        model = {
            "architecture_id": science["architecture_id"],
            "vocab_size": science["vocab_size"],
            "layers": science["layers"],
            "hidden_size": science["hidden_size"],
            "heads": science["heads"],
            "head_dim": science["head_dim"],
            "rope_dim": science["rope_dim"],
            "ffn_hidden_size": science["ffn_hidden_size"],
            "max_sequence_length": science["context_length"],
            "rms_norm_eps": science["rms_norm_eps"],
            "memory_norm_eps": science.get("memory_norm_eps", science["rms_norm_eps"]),
            "initializer_std": science["initializer_std"],
            "dropout": science["dropout"],
            "initialization_seed": science["seed"],
        }
        return model, dict(science["architecture"])
    if isinstance(raw.get("model"), dict) and isinstance(raw.get("architecture"), dict):
        resolved = raw["model"]
        training = raw.get("training", {})
        model = {
            "architecture_id": raw.get("architecture_id", raw.get("public_config_id", "paper-model")),
            "vocab_size": resolved["vocab_size"],
            "layers": resolved["layers"],
            "hidden_size": resolved["hidden_size"],
            "heads": resolved["heads"],
            "head_dim": resolved["head_dim"],
            "rope_dim": resolved["positional_dim"],
            "ffn_hidden_size": resolved["ffn_hidden_size"],
            "max_sequence_length": resolved["context_length"],
            "rms_norm_eps": resolved["rms_norm_eps"],
            "memory_norm_eps": resolved.get("memory_norm_eps", resolved["rms_norm_eps"]),
            "initializer_std": resolved["initializer_std"],
            "dropout": resolved["dropout"],
            "initialization_seed": training.get("seed", 20_261_027),
        }
        return model, dict(raw["architecture"])
    runtime = raw.get("resolved_runtime")
    if not isinstance(runtime, dict) or not isinstance(runtime.get("model"), dict):
        raise ValueError("paper config has no supported result-independent model contract")
    model = dict(runtime["model"])
    specification = model.pop("spec", None)
    if not isinstance(specification, dict):
        raise ValueError("paper model contract is missing its architecture spec")
    return model, specification


def _loop_contract(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a looped model contract from either public config layout.

    Fixed-depth configurations use a ``science`` wrapper, while the scaling,
    sharing-span, recursion-depth, and compression registries store the same
    resolved science fields at the top level.  Neither layout requires an
    observed result or a checkpoint identity to build the model.
    """
    model = raw.get("science", raw)
    if not isinstance(model, dict):
        raise ValueError("paper config has no looped science contract")
    specification = model.get("architecture")
    if not isinstance(specification, dict):
        raise ValueError("looped paper config is missing its architecture")
    required = (
        "vocab_size", "layers", "hidden_size", "heads", "head_dim",
        "rope_dim", "ffn_hidden_size", "loops", "context_length",
    )
    missing = [key for key in required if key not in model]
    if missing:
        raise ValueError(f"looped paper config is missing fields: {missing}")
    return model, dict(specification)


def _loop_common(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "vocab_size": int(model["vocab_size"]),
        "num_layers": int(model["layers"]),
        "hidden_size": int(model["hidden_size"]),
        "num_heads": int(model["heads"]),
        "head_dim": int(model["head_dim"]),
        "position_dim": int(model["rope_dim"]),
        "ffn_hidden_size": int(model["ffn_hidden_size"]),
        "recursions": int(model["loops"]),
        "context_length": int(model["context_length"]),
        "rms_norm_eps": float(model.get("rms_norm_eps", 1e-6)),
        "initializer_std": float(model.get("initializer_std", 0.02)),
        "dropout": float(model.get("dropout", 0.0)),
        "initialization_seed": int(model.get("seed", 20_261_027)),
        "backend": str(model.get("backend", "reference")),
    }


def load_loop_paper_config(raw: dict[str, Any]) -> LoopPaperModelConfig:
    """Parse one result-independent looped paper configuration.

    The loader covers the four scaling families, fixed-depth TALA+SWA and
    LPT-MLA+SWA, recursion/compression sweeps, grouped Base writers, and the
    registered untied/non-uniform architectural ablations.
    """
    model, spec = _loop_contract(raw)
    common = _loop_common(model)
    top_family = str(model.get("family", "")).upper()
    spec_family = str(spec.get("family", "")).upper()
    source_family = str(spec.get("source_family", "")).upper()
    mode = str(spec.get("mode", "")).lower()
    variant = str(spec.get("variant", "")).upper()

    is_tala_swa = (
        "TALA_HYBRID_LOCAL64" in {top_family, spec_family, source_family}
        or variant == "TALA-HYBRID-LOCAL64"
    )
    is_tala = is_tala_swa or "base_width" in spec or (
        source_family == "GALL_NEW_TIED"
    ) or mode.startswith("gall")
    if is_tala:
        recursions = int(common["recursions"])
        if "stage_widths" in spec:
            stage_widths = tuple(int(value) for value in spec["stage_widths"])
        elif "r1_stage_width" in spec:
            stage_widths = (
                int(spec["r1_stage_width"]),
                *(int(value) for value in spec.get("late_widths", [])),
            )
        elif "stage_width" in spec:
            stage_widths = (int(spec["stage_width"]),) * recursions
        elif "late_widths" in spec:
            # The historical non-uniform arm intentionally has no R1 Stage.
            stage_widths = (0, *(int(value) for value in spec["late_widths"]))
        else:
            raise ValueError("TALA paper config is missing its Stage widths")
        if len(stage_widths) != recursions:
            raise ValueError(
                f"TALA Stage width count {len(stage_widths)} != recursions {recursions}"
            )
        tied_stage = bool(
            spec.get(
                "tied_stage",
                spec.get(
                    "stage_codec_shared_across_recursions",
                    spec.get("stage_codec_tied_across_recursions", False),
                ),
            )
        )
        if is_tala_swa:
            tied_stage = bool(spec.get("stage_codec_tied_across_recursions", True))
        return TALAConfig(
            **common,
            architecture="tala_swa" if is_tala_swa else "tala",
            group_span=(
                int(common["num_layers"])
                if is_tala_swa else int(spec.get("group_size", common["num_layers"]))
            ),
            base_width=int(spec["base_width"]),
            stage_widths=stage_widths,
            tied_stage=tied_stage,
            local_window=(int(spec["local_window"]) if is_tala_swa else None),
            stage_initialization_seed=int(
                model.get("new_parameter_seed", model.get("seed", 20_261_118))
            ),
        )

    is_vanilla = top_family == "LT-MHA-NATIVE" or str(
        spec.get("source_architecture_id", "")
    ).upper() == "B_LT_MHA_NATIVE_X4"
    is_lpt_swa = (
        "LPT_MLA_LOCAL64_ISOKV" in {top_family, source_family}
        or variant == "LPT-LOCAL64"
    )
    is_lpt = is_lpt_swa or spec_family == "LPT-MLA" or top_family == "LPT-MLA"
    is_lt = (
        spec_family in {"LT-MLA", "LT-MLA-4"}
        or source_family in {"LT_SMALL", "LT_MLA"}
        or top_family.startswith("LT-MLA")
        or top_family in {"LT_SMALL", "LT_MLA"}
    )
    if is_vanilla:
        architecture = "vanilla_lt"
        latent_width = None
    elif is_lpt_swa:
        architecture = "lpt_mla_swa"
        latent_width = int(spec.get("rank_lpt", spec.get("rank")))
    elif is_lpt:
        architecture = "lpt_mla"
        latent_width = int(spec.get("rank_lpt", spec.get("rank")))
    elif is_lt:
        architecture = "lt_mla"
        latent_width = int(
            spec.get("rank_lt", spec.get("rank", spec.get("rank_lpt")))
        )
    else:
        raise ValueError(
            "unsupported public looped paper family: "
            f"top={top_family!r}, spec={spec_family!r}, source={source_family!r}"
        )
    return BaselineConfig(
        **common,
        architecture=architecture,
        latent_width=latent_width,
        local_window=(int(spec["local_window"]) if is_lpt_swa else None),
        tied_memory=bool(spec.get("parameters_shared_across_recursions", True)),
    )


def build_loop_paper_model(config: LoopPaperModelConfig) -> nn.Module:
    if isinstance(config, TALAConfig):
        return build_model(config)
    return build_baseline_model(config)


def load_nonloop_paper_config(
    raw: dict[str, Any],
    *,
    initialization_artifact_root: Path | None = None,
) -> PaperModelConfig:
    """Parse one N01 configuration without consulting observed results.

    The learned-table and direct-projection arms use deterministic frozen
    initialization artifacts.  Their public configuration remains parseable,
    while model construction requires ``initialization_artifact_root`` and
    the filenames generated by ``tala.prepare_nonloop_initialization``.
    """
    model, spec = _paper_model(raw)
    mode = str(spec["mode"])
    common = {
        "architecture_id": str(model["architecture_id"]),
        "mode": mode,
        "vocab_size": int(model["vocab_size"]),
        "num_layers": int(model["layers"]),
        "hidden_size": int(model["hidden_size"]),
        "num_heads": int(model["heads"]),
        "head_dim": int(model["head_dim"]),
        "position_dim": int(model["rope_dim"]),
        "ffn_hidden_size": int(model["ffn_hidden_size"]),
        "context_length": int(model["max_sequence_length"]),
        "rms_norm_eps": float(model.get("rms_norm_eps", 1e-6)),
        "initializer_std": float(model.get("initializer_std", 0.02)),
        "dropout": float(model.get("dropout", 0.0)),
        "initialization_seed": int(model.get("initialization_seed", 20_261_027)),
        "backend": str(model.get("backend", "reference")),
    }
    if mode in VERIFIED_STRONG_KV_MODES:
        return StrongKVConfig(
            **common,
            rank=int(spec["rank"]) if spec.get("rank") is not None else None,
            kv_heads=int(spec["kv_heads"]) if spec.get("kv_heads") is not None else None,
            self_layers=int(spec["self_layers"]) if spec.get("self_layers") is not None else None,
            cross_layers=int(spec["cross_layers"]) if spec.get("cross_layers") is not None else None,
            local_window=int(spec["window"]) if spec.get("window") is not None else None,
        )
    if mode not in VERIFIED_MODES:
        raise ValueError(f"unsupported public non-loop paper mode: {mode}")
    artifact = Path(initialization_artifact_root) if initialization_artifact_root else None
    return NonLoopConfig(
        **common,
        memory_norm_eps=float(model.get("memory_norm_eps", model.get("rms_norm_eps", 1e-6))),
        base_rank=int(spec["base_rank"]) if spec.get("base_rank") is not None else None,
        stage_rank=int(spec["stage_rank"]) if spec.get("stage_rank") is not None else None,
        mla_rank=int(spec["rank"]) if mode == "mla" else None,
        layer_ranks=(
            tuple(int(value) for value in spec["layer_ranks"])
            if spec.get("layer_ranks") is not None else None
        ),
        base_k_rank=int(spec["base_k_rank"]) if spec.get("base_k_rank") is not None else None,
        base_v_rank=int(spec["base_v_rank"]) if spec.get("base_v_rank") is not None else None,
        local_kind=str(spec["local_kind"]) if spec.get("local_kind") is not None else None,
        hash_rows=int(spec["hash_rows"]) if spec.get("hash_rows") is not None else None,
        hash_rank=int(spec["hash_rank"]) if spec.get("hash_rank") is not None else None,
        stage_start_layer=int(spec.get("stage_start_layer", 1)),
        initial_table_path=(
            str(artifact / "TALA_LEARNED_TABLE_INITIALIZATION.pt")
            if mode == "shared_table_mla" and artifact else None
        ),
        initial_projection_path=(
            str(artifact / "MLA_DIRECTKV_INITIALIZATION.pt")
            if mode == "direct_embedding_mla" and artifact else None
        ),
    )


def build_nonloop_paper_model(config: PaperModelConfig) -> nn.Module:
    if isinstance(config, StrongKVConfig):
        return build_strong_kv_model(config)
    return build_nonloop_model(config)
