"""Process-wide singletons for the heavy shared models.

CLIP (relevance / litter score) and LoFTR (scene match, alignment) are used by
several methods and by the API gates. Each consumer used to construct its own
instance, so the same weights were loaded repeatedly: the GUI warm-up preloaded
models that the method runner then ignored (its first analysis still paid ~6.5 s),
and the API held two CLIP models at once — its own gate plus the hybrid runner's.

Going through these factories means one instance per (device, backend), shared
by every caller, and a warm-up genuinely warms what the runners will use.
"""
from __future__ import annotations

import threading
from functools import lru_cache

try:
    from .relevance import RelevanceGate
    from .scene_match import SceneMatcher
except ImportError:
    from relevance import RelevanceGate
    from scene_match import SceneMatcher


# A host that builds its own configured instances (the API, which applies
# thresholds from .env) registers them here, so method runners reuse those
# instead of constructing defaults alongside them.
_registered: dict[str, object] = {}


def register(matcher: SceneMatcher | None = None, gate: RelevanceGate | None = None) -> None:
    if matcher is not None:
        _registered["matcher"] = matcher
    if gate is not None:
        _registered["gate"] = gate


# Construction must be serialised: lru_cache does not hold its lock across the
# wrapped call, so a warm-up thread and a user-triggered analysis starting at
# the same moment would each load their own copy of the model — and the user
# would still wait the full loading time despite the warm-up running.
_build_lock = threading.Lock()


@lru_cache(maxsize=4)
def _build_scene_matcher(device: str, backend: str) -> SceneMatcher:
    return SceneMatcher(backend=backend, device=device)


@lru_cache(maxsize=4)
def _build_relevance_gate(device: str) -> RelevanceGate:
    return RelevanceGate(device=device)


def get_scene_matcher(device: str = "auto", backend: str = "auto") -> SceneMatcher:
    registered = _registered.get("matcher")
    if registered is not None:
        return registered
    with _build_lock:
        return _build_scene_matcher(device, backend)


def get_relevance_gate(device: str = "auto") -> RelevanceGate:
    registered = _registered.get("gate")
    if registered is not None:
        return registered
    with _build_lock:
        return _build_relevance_gate(device)


def is_warm(device: str = "auto", backend: str = "auto") -> bool:
    """True when both models are already built (nothing left to load)."""
    if _registered.get("matcher") is not None and _registered.get("gate") is not None:
        return True
    return bool(_build_scene_matcher.cache_info().currsize
                and _build_relevance_gate.cache_info().currsize)


def preload(device: str = "auto") -> dict[str, bool]:
    """Load the models AND run one dummy pass through them (blocking).

    Constructing the models is only part of the cost: the first real inference
    also pays for CUDA kernel initialisation, and the SSIM helper imports
    scikit-image lazily. Without this dummy pass the first analysis still took
    ~5 s after "preloading". Feeding two tiny throwaway images moves all of
    that into the warm-up.
    """
    import tempfile
    from pathlib import Path

    import cv2
    import numpy as np

    matcher = get_scene_matcher(device=device)
    gate = get_relevance_gate(device=device)
    status = {"scene_match": bool(matcher.available), "relevance": bool(gate.available)}

    try:
        with tempfile.TemporaryDirectory(prefix="warmup-") as tmp:
            rng = np.random.default_rng(0)
            base = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
            first, second = Path(tmp) / "a.png", Path(tmp) / "b.png"
            cv2.imwrite(str(first), base)
            cv2.imwrite(str(second), cv2.GaussianBlur(base, (5, 5), 0))
            if status["relevance"]:
                gate.check(first)
                gate.litter_score(first)
            if status["scene_match"]:
                matcher.match(first, second)
                try:
                    from .hybrid_signals import aligned_diff_ratio
                except ImportError:
                    from hybrid_signals import aligned_diff_ratio
                aligned_diff_ratio(matcher, first, second)  # also imports skimage
    except Exception:  # a failed warm-up must never break startup
        pass

    return status
