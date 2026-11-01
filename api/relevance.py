"""Backward-compatible re-export.

The zero-shot CLIP relevance gate now lives in ``launcher.relevance`` so that it
can be used both by this API (as a first-line spam filter) and by the launcher
(as a selectable ``clip_relevance`` method). Import from there directly in new
code; this shim keeps existing imports working.
"""
from __future__ import annotations

from launcher.relevance import (  # noqa: F401
    RELEVANCE_PROMPTS,
    RelevanceGate,
    RelevanceResult,
)

__all__ = ["RelevanceGate", "RelevanceResult", "RELEVANCE_PROMPTS"]
