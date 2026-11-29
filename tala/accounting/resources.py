"""Auditable parameter and logical persistent-memory accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ..baseline_config import BaselineConfig
from ..config import TALAConfig
from ..models.baseline_transformer import build_baseline_model
from ..models.loop_transformer import build_model


ModelConfig = TALAConfig | BaselineConfig


@dataclass(frozen=True)
class ResourceSummary:
    architecture: str
    unique_parameters: int
    kv_bytes_per_token_model: float
    kv_bytes_per_token_per_physical_layer: float
    context_length_for_window_amortization: int
    scalar_bytes: int

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def count_parameters(cfg: ModelConfig) -> int:
    """Count unique trainable parameters without allocating paper-scale weights."""
    with torch.device("meta"):
        model = (
            build_model(cfg)
            if isinstance(cfg, TALAConfig)
            else build_baseline_model(cfg)
        )
    return sum(parameter.numel() for parameter in model.parameters())


def logical_kv_bytes(
    cfg: ModelConfig,
    *,
    context_length: int | None = None,
    scalar_bytes: int = 2,
) -> tuple[float, float]:
    """Return whole-model and per-physical-layer logical persistent bytes/token.

    For standard TALA, Base is stored once per causal group, Stage once for
    every layer execution, and Positional Key once per physical layer.  The
    official TALA+SWA path stores one full-history Base+R1-Stage+Pos bank and
    three full-head Local-W banks (K, V, and positional state) amortized over
    the selected context.  Training activations and decoded reconstruction
    buffers are deliberately excluded.
    """
    if scalar_bytes <= 0:
        raise ValueError("scalar_bytes must be positive")
    length = cfg.context_length if context_length is None else context_length
    if length <= 0:
        raise ValueError("context_length must be positive")
    layers = cfg.num_layers
    if isinstance(cfg, BaselineConfig):
        if cfg.architecture == "vanilla_lt":
            per_layer_scalars = (
                cfg.recursions * 2 * cfg.hidden_size + cfg.position_dim
            )
        elif cfg.architecture == "lt_mla":
            per_layer_scalars = cfg.recursions * (
                int(cfg.latent_width or 0) + cfg.position_dim
            )
        elif cfg.architecture == "lpt_mla":
            per_layer_scalars = int(cfg.latent_width or 0) + cfg.position_dim
        else:
            window = min(cfg.local_window or 0, length)
            per_layer_scalars = int(cfg.latent_width or 0) + cfg.position_dim
            per_layer_scalars += (
                (cfg.recursions - 1)
                * window
                * (2 * cfg.hidden_size + cfg.position_dim)
                / length
            )
        whole = float(scalar_bytes * layers * per_layer_scalars)
    elif cfg.architecture == "tala":
        latent_scalars = (
            cfg.base_writer_count * cfg.base_width
            + layers * sum(cfg.stage_widths)
            + layers * cfg.position_dim
        )
        whole = float(scalar_bytes * latent_scalars)
    else:
        window = min(cfg.local_window or 0, length)
        global_scalars = cfg.base_width + layers * cfg.stage_width + layers * cfg.position_dim
        # Three later recursions each keep Local K, V, and positional state.
        local_scalars = (
            (cfg.recursions - 1)
            * layers
            * window
            * (2 * cfg.hidden_size + cfg.position_dim)
            / length
        )
        whole = float(scalar_bytes * (global_scalars + local_scalars))
    return whole, whole / layers


def summarize(cfg: ModelConfig, *, context_length: int | None = None) -> ResourceSummary:
    whole, per_layer = logical_kv_bytes(cfg, context_length=context_length)
    return ResourceSummary(
        architecture=cfg.architecture,
        unique_parameters=count_parameters(cfg),
        kv_bytes_per_token_model=whole,
        kv_bytes_per_token_per_physical_layer=per_layer,
        context_length_for_window_amortization=context_length or cfg.context_length,
        scalar_bytes=2,
    )
