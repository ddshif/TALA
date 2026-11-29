"""Exact compatibility implementations for paper-only architecture variants."""

from .nonloop import NonLoopConfig, NonLoopTransformer, build_nonloop_model
from .strong_kv import StrongKVConfig, StrongKVTransformer, build_strong_kv_model

__all__ = [
    "NonLoopConfig",
    "NonLoopTransformer",
    "StrongKVConfig",
    "StrongKVTransformer",
    "build_nonloop_model",
    "build_strong_kv_model",
]
