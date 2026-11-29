"""Validated model configuration for the standalone TALA implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


Architecture = Literal["tala", "tala_swa"]
Backend = Literal["reference", "sdpa", "flex"]


@dataclass(frozen=True)
class TALAConfig:
    """Configuration shared by TALA and the official TALA+SWA path.

    ``num_layers`` is the number of physical layers and ``recursions`` is the
    number of executions of that physical stack.  Projection parameters are
    shared across recursions; latent states are not.
    """

    architecture: Architecture = "tala"
    vocab_size: int = 50_257
    num_layers: int = 12
    hidden_size: int = 768
    num_heads: int = 12
    head_dim: int = 64
    position_dim: int = 32
    ffn_hidden_size: int = 3_072
    recursions: int = 4
    context_length: int = 4_096
    group_span: int = 12
    base_width: int = 448
    stage_widths: tuple[int, ...] = (112, 112, 112, 112)
    tied_stage: bool = True
    local_window: int | None = None
    rms_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    dropout: float = 0.0
    backend: Backend = "reference"
    initialization_seed: int = 20_261_027
    stage_initialization_seed: int = 20_261_118

    def __post_init__(self) -> None:
        if self.architecture not in ("tala", "tala_swa"):
            raise ValueError(f"unsupported architecture: {self.architecture}")
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")
        if self.ffn_hidden_size <= 0 or self.recursions <= 0:
            raise ValueError("ffn_hidden_size and recursions must be positive")
        if self.num_layers <= 0 or self.num_layers % self.group_span:
            raise ValueError("group_span must be a positive divisor of num_layers")
        if len(self.stage_widths) != self.recursions:
            raise ValueError("stage_widths must contain one width per recursion")
        if any(width < 0 or width % 4 for width in (self.base_width, *self.stage_widths)):
            raise ValueError("paper latent widths must be nonnegative and 4-aligned")
        if self.tied_stage and len(set(self.stage_widths)) != 1:
            raise ValueError("tied_stage requires one common Stage width")
        if self.dropout != 0.0:
            raise ValueError("paper models use dropout=0")
        if self.backend not in ("reference", "sdpa", "flex"):
            raise ValueError(f"unsupported attention backend: {self.backend}")
        if self.architecture == "tala_swa":
            if self.group_span != self.num_layers:
                raise ValueError("the official TALA+SWA path has one full-stack Base writer")
            if not self.tied_stage or self.stage_widths[0] <= 0:
                raise ValueError("the official TALA+SWA path uses a nonzero tied Stage")
            if self.local_window is None or self.local_window <= 0:
                raise ValueError("tala_swa requires a positive local_window")
        elif self.local_window is not None:
            raise ValueError("local_window is only valid for tala_swa")

    @property
    def stage_width(self) -> int:
        if not self.tied_stage:
            raise ValueError("stage_width is only defined for tied Stage projections")
        return self.stage_widths[0]

    @property
    def base_writer_count(self) -> int:
        return self.num_layers // self.group_span

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["stage_widths"] = list(self.stage_widths)
        return value

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TALAConfig":
        value = dict(raw)
        if "stage_widths" in value:
            value["stage_widths"] = tuple(int(x) for x in value["stage_widths"])
        return cls(**value)

    @classmethod
    def paper_tala_l18(cls) -> "TALAConfig":
        return cls(
            architecture="tala", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608, group_span=18,
            base_width=704, stage_widths=(176, 176, 176, 176),
        )

    @classmethod
    def paper_tala_swa_e77e(cls) -> "TALAConfig":
        return cls(
            architecture="tala_swa", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608, group_span=18,
            base_width=1_088, stage_widths=(272, 272, 272, 272),
            local_window=64,
        )
