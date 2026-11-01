from __future__ import annotations

import os
from dataclasses import dataclass


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ApiConfig:
    method_id: str
    device: str
    force_cpu: bool
    verdict_cleaned_threshold: float
    verdict_partial_threshold: float
    overlap_warning_threshold: float
    api_host: str
    api_port: int
    # Relevance gate (first-line spam / off-topic filter, zero-shot CLIP)
    relevance_enabled: bool
    relevance_model: str
    relevance_pretrained: str
    relevance_min_prob: float
    relevance_uncertain_margin: float
    relevance_on_uncertain: str
    # Scene-consistency check: before/after must be the same location.
    # Backend "auto" prefers LoFTR (kornia), falls back to SIFT.
    scene_match_enabled: bool
    scene_match_backend: str
    scene_match_min_inliers: int
    scene_match_min_inlier_ratio: float
    scene_match_min_overlap: float
    scene_match_on_uncertain: str


def load_config() -> ApiConfig:
    return ApiConfig(
        # Запасное значение совпадает с поставляемым в api/.env. Раньше здесь стояло
        # "yolo26_seg": запуск API в обход run-api.ps1 молча давал другой путь вердикта
        # (без фьюжна, анти-тампера и гейтов), и отличить это по ответу было нельзя.
        method_id=os.getenv("METHOD_ID", "hybrid").strip(),
        device=os.getenv("DEVICE", "auto").strip(),
        force_cpu=os.getenv("FORCE_CPU", "").strip().lower() in {"1", "true", "yes"},
        verdict_cleaned_threshold=_float_env("VERDICT_CLEANED_THRESHOLD", 0.7),
        verdict_partial_threshold=_float_env("VERDICT_PARTIAL_THRESHOLD", 0.3),
        overlap_warning_threshold=_float_env("OVERLAP_WARNING_THRESHOLD", 0.5),
        api_host=os.getenv("API_HOST", "127.0.0.1").strip(),
        api_port=_int_env("API_PORT", 8000),
        relevance_enabled=_bool_env("RELEVANCE_ENABLED", True),
        relevance_model=os.getenv("RELEVANCE_MODEL", "ViT-B-32").strip(),
        relevance_pretrained=os.getenv("RELEVANCE_PRETRAINED", "openai").strip(),
        relevance_min_prob=_float_env("RELEVANCE_MIN_PROB", 0.5),
        relevance_uncertain_margin=_float_env("RELEVANCE_UNCERTAIN_MARGIN", 0.15),
        relevance_on_uncertain=os.getenv("RELEVANCE_ON_UNCERTAIN", "relevant").strip(),
        scene_match_enabled=_bool_env("SCENE_MATCH_ENABLED", True),
        scene_match_backend=os.getenv("SCENE_MATCH_BACKEND", "auto").strip(),
        scene_match_min_inliers=_int_env("SCENE_MATCH_MIN_INLIERS", 15),
        scene_match_min_inlier_ratio=_float_env("SCENE_MATCH_MIN_INLIER_RATIO", 0.12),
        scene_match_min_overlap=_float_env("SCENE_MATCH_MIN_OVERLAP", 0.10),
        scene_match_on_uncertain=os.getenv("SCENE_MATCH_ON_UNCERTAIN", "accept").strip(),
    )
