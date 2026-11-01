from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from launcher.core import AnalysisResult
from launcher.hybrid_fusion import FUSION_CONFIG

from .config import ApiConfig
from .schemas import PairAnalysisResponse, VerdictKind

VERDICT_LABELS = {
    "cleaned": "Vyčistené",
    "partially_cleaned": "Čiastočne vyčistené",
    "not_cleaned": "Nevyčistené",
}

VERDICT_RANK = {
    "not_cleaned": 0,
    "partially_cleaned": 1,
    "cleaned": 2,
}


def _clamp_score(value: float) -> int:
    return int(max(0, min(100, round(value))))


def _removed_area_ratio(before_ratio: float, before_px: int, after_px: int, after_ratio: float | None = None) -> float:
    """Podiel záberu „pred“, z ktorého odpad zmizol: plocha masiek pred × úbytok plochy.

    Úbytok sa berie z podielov plochy, ak sú k dispozícii — snímky môžu mať rôzne rozlíšenie.
    """
    if before_ratio > 0 and after_ratio is not None:
        removal = max(0.0, min(1.0, (before_ratio - after_ratio) / before_ratio))
        return round(before_ratio * removal, 6)
    if before_px <= 0:
        return 0.0
    removal = max(0.0, min(1.0, (before_px - after_px) / before_px))
    return round(max(0.0, before_ratio) * removal, 6)


def _verdict_from_ratio(ratio: float, config: ApiConfig) -> VerdictKind:
    if ratio >= config.verdict_cleaned_threshold:
        return "cleaned"
    if ratio >= config.verdict_partial_threshold:
        return "partially_cleaned"
    return "not_cleaned"


def _score_from_verdict(verdict: VerdictKind, ratio: float) -> int:
    if verdict == "cleaned":
        return _clamp_score(85 + ratio * 15)
    if verdict == "partially_cleaned":
        return _clamp_score(40 + ratio * 30)
    return _clamp_score(ratio * 20)


def hybrid_points(
    verdict: VerdictKind, score: float, cfg: dict | None = None, area_removal: float | None = None
) -> int:
    """Body za dvojicu z hybridného skóre: lineárne v rámci pásma verdiktu.

    `_score_from_verdict` počíta s prahmi ostatných metód (0.3 / 0.7). Pásma hybridu
    boli úzke (pôvodne `tau_partial` 0.075, `tau_cleaned` 0.15), takže tam „čiastočne vyčistené“
    dostávalo vždy 42–44 bodov namiesto zamýšľaných 40–70. Skóre sa preto najprv
    prepočíta na polohu v pásme: upratané 85–100, čiastočne 40–70.

    „Nevyčistené“ nedostane nič — pri hybride to znamená aj zastavenie bránou
    (iné miesto, žiadny odpad na snímke pred, odpad mimo záberu).

    Pri „upratané“ so známym úbytkom plochy odpadu `area_removal` (r) je kvalita
    85 + 15·r: dvojica už prešla všetkými bránami a kvalita hovorí, aký podiel odpadu
    zmizol. Lineárne pásmo podľa s by úplné upratanie hodnotilo okolo 88, lebo poctivé
    upratania majú s najviac okolo 0,79 (AI/experiments.md, 01.11.2026).
    """
    c = {**FUSION_CONFIG, **(cfg or {})}
    tau_c, tau_p = float(c["tau_cleaned"]), float(c["tau_partial"])
    s = max(0.0, min(1.0, float(score)))
    if verdict == "cleaned":
        if area_removal is not None:
            return _clamp_score(85 + 15 * max(0.0, min(1.0, float(area_removal))))
        return _clamp_score(85 + 15 * (s - tau_c) / max(1.0 - tau_c, 1e-6))
    if verdict == "partially_cleaned":
        return _clamp_score(40 + 30 * (s - tau_p) / max(tau_c - tau_p, 1e-6))
    return 0


def _encode_preview_base64(
    preview_path: Path | None, max_side: int = 1280, jpeg_quality: int = 85
) -> str | None:
    """Encode the preview for transport: downscale + JPEG.

    The raw preview can be a multi-megabyte PNG (a 12MP phone pair produced an
    18 MB preview), which made the base64 payload stall the mobile client.
    Downscaling to `max_side` and re-encoding as JPEG keeps it in the low
    hundreds of KB. Falls back to the raw bytes if OpenCV is unavailable.
    """
    if preview_path is None or not preview_path.exists():
        return None
    try:
        import cv2

        image = cv2.imread(str(preview_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("unreadable preview")
        h, w = image.shape[:2]
        scale = min(max_side / max(h, w, 1), 1.0)
        if scale < 1.0:
            image = cv2.resize(
                image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
            )
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise ValueError("jpeg encode failed")
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        encoded = base64.b64encode(preview_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def _build_yolo_verdict(result: AnalysisResult, config: ApiConfig, pair_index: int) -> PairAnalysisResponse:
    metrics = result.metrics
    before_count = int(metrics.get("before_instance_count", 0))
    after_count = int(metrics.get("after_instance_count", 0))
    removed = max(0, before_count - after_count)
    remaining = after_count

    improvement_ratio = removed / before_count if before_count else 0.0

    mask_delta = float(metrics.get("mask_area_delta_ratio", 0.0))
    if mask_delta < 0:
        area_improvement = min(1.0, abs(mask_delta) * 4)
        improvement_ratio = max(improvement_ratio, area_improvement)

    verdict = _verdict_from_ratio(improvement_ratio, config)
    reasons: list[str] = []

    if remaining > 0:
        reasons.append(
            f"Na fotografii po čistení zostáva {remaining} objekt(ov) pripomínajúcich odpad."
        )
    if removed > 0:
        reasons.append(f"Odstránených alebo zmenšených objektov: {removed}.")
    if before_count == 0 and after_count == 0:
        reasons.append("Na fotografiách nebol zistený žiadny odpad — skontrolujte kvalitu snímok.")
        verdict = "not_cleaned"
    elif verdict == "cleaned":
        reasons.append("Výrazné zlepšenie: na fotografii po čistení je podstatne menej odpadu.")
    elif verdict == "partially_cleaned":
        reasons.append("Čistenie je viditeľné, ale plocha nie je vyčistená úplne.")

    summary = (
        f"Pred: {before_count} objekt(ov), po: {after_count}. "
        f"{'Plocha je vyčistená.' if verdict == 'cleaned' else 'Je potrebné ďalšie čistenie.' if verdict == 'not_cleaned' else 'Čistenie bolo vykonané čiastočne.'}"
    )

    return PairAnalysisResponse(
        verdict=verdict,
        verdictLabel=VERDICT_LABELS[verdict],
        score=_score_from_verdict(verdict, improvement_ratio),
        summary=summary,
        remainingTrashObjects=remaining,
        removedTrashObjects=removed,
        removedAreaRatio=_removed_area_ratio(
            float(metrics.get("before_mask_area_ratio", 0.0)),
            int(metrics.get("before_mask_area_px", 0)),
            int(metrics.get("after_mask_area_px", 0)),
            float(metrics["after_mask_area_ratio"]) if "after_mask_area_ratio" in metrics else None,
        ),
        reasons=reasons,
        previewBase64=_encode_preview_base64(result.preview_image_path),
        methodId=result.method_id,
        pairIndex=pair_index,
    )


def _build_efficientnet_verdict(result: AnalysisResult, config: ApiConfig, pair_index: int) -> PairAnalysisResponse:
    metrics = result.metrics
    cleanup_score = float(metrics.get("cleanup_score", 0.0))
    before_dirty = float(metrics.get("before_dirty_prob", 0.0))
    after_dirty = float(metrics.get("after_dirty_prob", 0.0))

    verdict = _verdict_from_ratio(cleanup_score, config)
    reasons: list[str] = [
        f"Znečistenie pred: {before_dirty * 100:.0f} %, po: {after_dirty * 100:.0f} %."
    ]

    if verdict == "cleaned":
        reasons.append("Fotografia po čistení je výrazne čistejšia ako pred ním.")
    elif verdict == "partially_cleaned":
        reasons.append("Zlepšenie je viditeľné, ale plocha stále vyzerá znečistená.")
    else:
        reasons.append("Medzi fotografiami pred a po nie je viditeľné výrazné zlepšenie.")

    summary = (
        f"Hodnotenie čistenia: {cleanup_score * 100:.0f} %. "
        f"{VERDICT_LABELS[verdict]}."
    )

    return PairAnalysisResponse(
        verdict=verdict,
        verdictLabel=VERDICT_LABELS[verdict],
        score=_score_from_verdict(verdict, cleanup_score),
        summary=summary,
        remainingTrashObjects=None,
        removedTrashObjects=None,
        reasons=reasons,
        previewBase64=_encode_preview_base64(result.preview_image_path),
        methodId=result.method_id,
        pairIndex=pair_index,
    )


def _build_change_detection_verdict(result: AnalysisResult, config: ApiConfig, pair_index: int) -> PairAnalysisResponse:
    metrics = result.metrics
    change_ratio = float(metrics.get("change_ratio", 0.0))
    overlap_ratio = float(metrics.get("overlap_ratio", 1.0))

    verdict = _verdict_from_ratio(change_ratio, config)
    reasons: list[str] = []

    if overlap_ratio < config.overlap_warning_threshold:
        reasons.append(
            "Fotografie pred a po sa zle prekrývajú — odfoťte pár z rovnakého uhla pre presnejšie hodnotenie."
        )
        if verdict == "cleaned":
            verdict = "partially_cleaned"

    if change_ratio >= config.verdict_cleaned_threshold:
        reasons.append("Medzi fotografiami sú viditeľné výrazné zmeny na ploche.")
    elif change_ratio >= config.verdict_partial_threshold:
        reasons.append("Zmeny sú prítomné, ale nepokrývajú všetok viditeľný odpad.")
    else:
        reasons.append("Medzi fotografiami neboli zistené významné zmeny.")

    summary = (
        f"Podiel zmenenej plochy: {change_ratio * 100:.0f} %. "
        f"{VERDICT_LABELS[verdict]}."
    )

    return PairAnalysisResponse(
        verdict=verdict,
        verdictLabel=VERDICT_LABELS[verdict],
        score=_score_from_verdict(verdict, change_ratio),
        summary=summary,
        remainingTrashObjects=None,
        removedTrashObjects=None,
        reasons=reasons,
        previewBase64=_encode_preview_base64(result.preview_image_path),
        methodId=result.method_id,
        pairIndex=pair_index,
    )


def build_irrelevant_verdict(
    reason: str | None,
    confidence: float | None,
    method_id: str,
    pair_index: int = 0,
    reason_code: str = "off_topic",
) -> PairAnalysisResponse:
    """Early-return response when a pair fails the relevance / pair checks.

    No analysis is run; the pair is reported as not_cleaned with score 0 and
    flagged relevant=False so the Node gateway can surface INVALID_CLEANUP_IMAGE.
    `reason_code` distinguishes an off-topic photo ("off_topic") from a
    same-location mismatch ("scene_mismatch").
    """
    message = reason or "Nahraté fotografie nesúvisia s čistením odpadu vo vonkajšom prostredí."
    return PairAnalysisResponse(
        verdict="not_cleaned",
        verdictLabel=VERDICT_LABELS["not_cleaned"],
        score=0,
        summary=message,
        remainingTrashObjects=None,
        removedTrashObjects=None,
        reasons=[message],
        previewBase64=None,
        methodId=method_id,
        pairIndex=pair_index,
        relevant=False,
        relevanceReason=message,
        relevanceConfidence=confidence,
        rejectionCode=reason_code,
    )


def _build_hybrid_verdict(result: AnalysisResult, config: ApiConfig, pair_index: int) -> PairAnalysisResponse:
    """Verdikt hybridu.

    `config` sa tu zámerne nepoužíva: pásma verdiktu už rozhodol `hybrid_fusion.fuse()`
    podľa `tau_cleaned` / `tau_partial` (laděných cez `tools/eval_hybrid.py tune`), a tie
    žijú na inej škále než `VERDICT_CLEANED_THRESHOLD` / `VERDICT_PARTIAL_THRESHOLD`
    z `.env` (hybrid 0.265 / 0.125 oproti 0.7 / 0.3). Parameter ostáva kvôli jednotnej signatúre
    s ostatnými `_build_*_verdict`. Pri ladení hybridu meňte `hybrid_fusion.FUSION_CONFIG`,
    nie `.env` — inak budete krútiť čísla, ktoré sa nikde neprejavia.
    """
    metrics = result.metrics
    verdict: VerdictKind = metrics.get("hybrid_verdict", "not_cleaned")  # type: ignore[assignment]
    cleanup_score = float(metrics.get("cleanup_score", 0.0))
    reasons = list(metrics.get("hybrid_reasons", []))
    removed = max(0, int(metrics.get("before_instance_count", 0)) - int(metrics.get("after_instance_count", 0)))
    remaining = int(metrics.get("after_instance_count", 0))
    points = hybrid_points(verdict, cleanup_score, area_removal=metrics.get("sig_yolo_area_removal"))
    # Súhrn z hybridu uvádza surové skóre fúzie (napr. 39/100 pri „upratané“), ktoré
    # žije na inej škále než body dvojice. Používateľ má vidieť kvalitu q (kap. 4), nie s.
    summary = re.sub(r"^Skóre \d+/100", f"Kvalita {points}/100", result.summary) if result.summary else None

    return PairAnalysisResponse(
        verdict=verdict,
        verdictLabel=VERDICT_LABELS[verdict],
        score=points,
        summary=summary or f"{VERDICT_LABELS[verdict]} ({points}/100).",
        remainingTrashObjects=remaining,
        removedTrashObjects=removed,
        removedAreaRatio=round(
            float(metrics.get("sig_before_area_ratio", 0.0)) * float(metrics.get("sig_yolo_area_removal", 0.0)), 6
        ),
        reasons=reasons or [result.summary],
        previewBase64=_encode_preview_base64(result.preview_image_path),
        methodId=result.method_id,
        pairIndex=pair_index,
    )


def build_pair_verdict(result: AnalysisResult, config: ApiConfig, pair_index: int = 0) -> PairAnalysisResponse:
    method_id = result.method_id

    if method_id == "hybrid":
        return _build_hybrid_verdict(result, config, pair_index)
    if method_id == "yolo26_seg":
        return _build_yolo_verdict(result, config, pair_index)
    if method_id == "efficientnet":
        return _build_efficientnet_verdict(result, config, pair_index)
    if method_id in {"siamese_unet", "siamese_dinov2", "sift_ransac", "changeformer", "changeformer_dinov2", "dinov2"}:
        return _build_change_detection_verdict(result, config, pair_index)

    cleanup_score = float(result.metrics.get("cleanup_score", result.metrics.get("change_ratio", 0.0)))
    verdict = _verdict_from_ratio(cleanup_score, config)
    return PairAnalysisResponse(
        verdict=verdict,
        verdictLabel=VERDICT_LABELS[verdict],
        score=_score_from_verdict(verdict, cleanup_score),
        summary=result.summary or VERDICT_LABELS[verdict],
        remainingTrashObjects=None,
        removedTrashObjects=None,
        reasons=[result.preview_text] if result.preview_text else [],
        previewBase64=_encode_preview_base64(result.preview_image_path),
        methodId=result.method_id,
        pairIndex=pair_index,
    )


def aggregate_pair_verdicts(pairs: list[PairAnalysisResponse]) -> dict[str, Any]:
    if not pairs:
        raise ValueError("At least one pair result is required")

    worst = min(pairs, key=lambda item: VERDICT_RANK[item.verdict])
    avg_score = int(round(sum(item.score for item in pairs) / len(pairs)))
    remaining_total = sum(item.remaining_trash_objects or 0 for item in pairs)
    removed_total = sum(item.removed_trash_objects or 0 for item in pairs)

    reasons: list[str] = []
    for item in pairs:
        if len(pairs) > 1:
            reasons.append(f"Pár {item.pair_index + 1}: {item.verdict_label.lower()}.")
        reasons.extend(item.reasons)

    summary_parts = [item.summary for item in pairs if item.summary]
    summary = summary_parts[0] if len(summary_parts) == 1 else (
        f"Analyzovaných párov: {len(pairs)}. Výsledok: {VERDICT_LABELS[worst.verdict].lower()}."
    )

    preview_base64 = next((item.preview_base64 for item in pairs if item.preview_base64), None)

    return {
        "verdict": worst.verdict,
        "verdictLabel": VERDICT_LABELS[worst.verdict],
        "score": avg_score,
        "summary": summary,
        "remainingTrashObjects": remaining_total if any(item.remaining_trash_objects is not None for item in pairs) else None,
        "removedTrashObjects": removed_total if any(item.removed_trash_objects is not None for item in pairs) else None,
        "reasons": reasons,
        "previewBase64": preview_base64,
        "pairs": [item.model_dump(by_alias=True) for item in pairs],
    }
