"""Token-Anchored Latent Attention research package.

The public API is intentionally small.  Paper-scale training and evaluation
entry points are exposed by the command-line modules under ``scripts/``.
"""

from .config import TALAConfig
from .baseline_config import BaselineConfig
from .models.baseline_transformer import (
    BaselineLoopedTransformer,
    build_baseline_model,
)
from .models.loop_transformer import LoopedTransformer, build_model
from .models.variants.nonloop import (
    NonLoopConfig,
    NonLoopTransformer,
    build_nonloop_model,
)
from .models.variants.strong_kv import (
    StrongKVConfig,
    StrongKVTransformer,
    build_strong_kv_model,
)
from .paper_config import (
    build_loop_paper_model,
    build_nonloop_paper_model,
    load_loop_paper_config,
    load_nonloop_paper_config,
)
from .prepare_nonloop_initialization import prepare_nonloop_initialization

__all__ = [
    "BaselineConfig",
    "BaselineLoopedTransformer",
    "LoopedTransformer",
    "NonLoopConfig",
    "NonLoopTransformer",
    "StrongKVConfig",
    "StrongKVTransformer",
    "TALAConfig",
    "build_baseline_model",
    "build_model",
    "build_nonloop_model",
    "build_strong_kv_model",
    "build_nonloop_paper_model",
    "build_loop_paper_model",
    "load_loop_paper_config",
    "load_nonloop_paper_config",
    "prepare_nonloop_initialization",
]
