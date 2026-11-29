"""Configurations for the looped baselines used in the TALA paper.

The baseline configuration is intentionally separate from :class:`TALAConfig`.
That keeps the memory lifetime of each architecture explicit instead of
turning it into a collection of loosely checked feature flags.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


BaselineArchitecture = Literal[
    "vanilla_lt",
    "lt_mla",
    "lpt_mla",
    "lpt_mla_swa",
]


@dataclass(frozen=True)
class BaselineConfig:
    """Resolved science configuration for one looped baseline.

    ``lt_mla`` writes one independent latent and Pos bank per recursion.
    ``lpt_mla`` writes them in recursion one and reuses them thereafter.
    ``lpt_mla_swa`` additionally exposes the current recursion's last
    ``local_window`` source positions through the same joint softmax.
    ``vanilla_lt`` writes independent dense content K/V per recursion while
    retaining the recursion-one positional bank, matching the native LT-MHA
    implementation used by the paper.
    """

    architecture: BaselineArchitecture
    vocab_size: int = 50_257
    num_layers: int = 12
    hidden_size: int = 768
    num_heads: int = 12
    head_dim: int = 64
    position_dim: int = 32
    ffn_hidden_size: int = 3_072
    recursions: int = 4
    context_length: int = 4_096
    latent_width: int | None = None
    local_window: int | None = None
    tied_memory: bool = True
    backend: Literal["reference", "sdpa", "flex"] = "reference"
    rms_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    dropout: float = 0.0
    initialization_seed: int = 20_261_027

    def __post_init__(self) -> None:
        if self.architecture not in (
            "vanilla_lt", "lt_mla", "lpt_mla", "lpt_mla_swa"
        ):
            raise ValueError(f"unsupported baseline: {self.architecture}")
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")
        if min(self.num_layers, self.recursions, self.ffn_hidden_size) <= 0:
            raise ValueError("layers, recursions and FFN width must be positive")
        if self.position_dim <= 0 or self.position_dim % 2:
            raise ValueError("position_dim must be a positive even number")
        if self.dropout != 0.0:
            raise ValueError("paper baselines use dropout=0")
        if self.backend not in ("reference", "sdpa", "flex"):
            raise ValueError(f"unsupported attention backend: {self.backend}")
        uses_latent = self.architecture != "vanilla_lt"
        if uses_latent:
            if self.latent_width is None or self.latent_width <= 0:
                raise ValueError("MLA/LPT baselines require latent_width")
            if self.latent_width % 4:
                raise ValueError("paper latent widths are 4-aligned")
        elif self.latent_width is not None:
            raise ValueError("vanilla_lt does not use a latent width")
        if self.architecture == "lpt_mla_swa":
            if self.local_window is None or self.local_window <= 0:
                raise ValueError("lpt_mla_swa requires local_window")
        elif self.local_window is not None:
            raise ValueError("local_window is only valid for lpt_mla_swa")
        if not self.tied_memory and self.architecture != "lt_mla":
            raise ValueError("only LT-MLA has a registered untied memory-codec path")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BaselineConfig":
        return cls(**raw)

    @classmethod
    def paper_vanilla_l18(cls) -> "BaselineConfig":
        return cls(
            architecture="vanilla_lt", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608,
        )

    @classmethod
    def paper_lt_mla_l18(cls) -> "BaselineConfig":
        return cls(
            architecture="lt_mla", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608, latent_width=160,
        )

    @classmethod
    def paper_lpt_mla_l18(cls) -> "BaselineConfig":
        return cls(
            architecture="lpt_mla", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608, latent_width=736,
        )

    @classmethod
    def paper_lpt_mla_swa_l18(cls) -> "BaselineConfig":
        return cls(
            architecture="lpt_mla_swa", num_layers=18, hidden_size=1_152,
            num_heads=18, ffn_hidden_size=4_608, latent_width=632,
            local_window=64,
        )
