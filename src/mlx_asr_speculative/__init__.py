"""Cross-architecture lossless speculative decoding for Apple Silicon ASR."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .pipeline import ConcurrentSpeculativePipeline, PipelineStats
from .resync import (
    SpeculativeConfig,
    extract_asr_body,
    find_resync_suffix,
    map_tiny_language,
    should_allow_resync,
)
from .scout import DraftRecord, TinyASRScout

if TYPE_CHECKING:
    from .verifier import AudioEncoding, Qwen3SpeculativeVerifier, SpeculativeResult

__all__ = [
    "AudioEncoding",
    "ConcurrentSpeculativePipeline",
    "DraftRecord",
    "PipelineStats",
    "Qwen3SpeculativeVerifier",
    "SpeculativeConfig",
    "SpeculativeResult",
    "TinyASRScout",
    "extract_asr_body",
    "find_resync_suffix",
    "map_tiny_language",
    "should_allow_resync",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name in {"AudioEncoding", "Qwen3SpeculativeVerifier", "SpeculativeResult"}:
        from . import verifier

        return getattr(verifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
