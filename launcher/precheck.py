"""Fast pre-flight check for the "after" photo, run on the device flow before
the full analysis is requested.

Purpose: the capture screen shows the "before" photo at 50% opacity so the user
can line up the same shot. This module answers, within about a second, whether
the shot they just took is usable — and if not, *why*, so the app can ask for a
retake while the user is still standing in the right place. Sending a bad pair
to the full pipeline instead wastes ~15 s and gives the user a verdict they
cannot act on.

Deliberately excludes the expensive parts (YOLO segmentation, EfficientNet):
this only answers "is this the same place, from the same angle, and not
obviously manipulated", not "how much was cleaned".
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


PRECHECK_CONFIG = {
    # Blur: variance of the Laplacian on the after photo (lower = blurrier).
    "min_sharpness": 60.0,
    # Darkness / overexposure on the after photo (mean grey 0-255).
    "min_brightness": 25.0,
    "max_brightness": 235.0,
    # Thresholds below the 5th percentile of genuine cleanup pairs, measured
    # over the labeled set (see experiments.md 2026-07-31). The first hand-set
    # values asked 22% of genuine "after" photos to be retaken — mostly via
    # min_scale=0.75, while real pairs go down to 0.66 at p5.
    # Framing: share of the before frame the after photo still covers.
    "min_overlap": 0.45,   # genuine p5 = 0.556
    "warn_overlap": 0.70,
    # Distance: scale of the after→before homography (<1 = user stood closer).
    "min_scale": 0.60,     # genuine p5 = 0.661
    "max_scale": 1.55,     # genuine p95 = 1.426
    # Rotation of the after frame relative to before, degrees.
    "warn_rotation_deg": 10.0,
    "max_rotation_deg": 22.0,   # genuine p95 = 16.0
    # Perspective distortion (|h20| + |h21| at the working resolution).
    "max_perspective": 0.0025,  # genuine p95 = 0.0014
    # Paint-over indicator (share of the changed area that is a flat fill).
    "max_flat_fill": 0.5,
    # Relevance of the after photo (share of "outdoor scene" prompts).
    "min_relevance": 0.5,
}


@dataclass
class PrecheckIssue:
    code: str        # off_topic | scene_mismatch | overlap | distance | rotation |
                     # perspective | blur | exposure | tamper | not_verifiable
    severity: str    # "block" (must retake) | "warn" (usable but worse)
    message: str     # Slovak, shown to the user


@dataclass
class PrecheckResult:
    ok: bool                       # no blocking issue
    retake_recommended: bool       # blocking, or enough warnings to be worth redoing
    issues: list[PrecheckIssue] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0

    @property
    def primary_message(self) -> str:
        if not self.issues:
            return "Fotografia je v poriadku."
        blocking = [i for i in self.issues if i.severity == "block"]
        return (blocking or self.issues)[0].message


def _sharpness_and_brightness(path: str | Path) -> tuple[float, float] | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = min(768.0 / max(h, w, 1), 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(image, cv2.CV_64F).var()), float(image.mean())


def _decompose_homography(homography) -> dict:
    """Scale / rotation / perspective of the after→before mapping.

    scale < 1 means the after photo is zoomed in relative to before (the user
    stood closer), so the hint is "step back" — and vice versa.
    """
    matrix = np.asarray(homography, dtype=np.float64)
    linear = matrix[:2, :2]
    determinant = float(abs(np.linalg.det(linear)))
    scale = float(np.sqrt(determinant)) if determinant > 0 else 0.0
    rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    perspective = float(abs(matrix[2, 0]) + abs(matrix[2, 1]))
    return {"scale": round(scale, 4), "rotation_deg": round(rotation, 2),
            "perspective": round(perspective, 6)}


def run_precheck(
    before_path: str | Path,
    after_path: str | Path,
    matcher=None,
    gate=None,
    cfg: dict | None = None,
) -> PrecheckResult:
    """Validate the freshly taken "after" photo against the "before" photo."""
    from time import perf_counter

    c = {**PRECHECK_CONFIG, **(cfg or {})}
    started = perf_counter()
    issues: list[PrecheckIssue] = []
    metrics: dict = {}

    # 1. Image quality (no models — microseconds).
    quality = _sharpness_and_brightness(after_path)
    if quality is not None:
        sharpness, brightness = quality
        metrics.update({"sharpness": round(sharpness, 1), "brightness": round(brightness, 1)})

        if sharpness < float(c["min_sharpness"]):
            issues.append(PrecheckIssue("blur", "block",
                                        "Fotografia je rozmazaná – podržte telefón stabilne a skúste znova."))
        if brightness < float(c["min_brightness"]):
            issues.append(PrecheckIssue("exposure", "warn",
                                        "Fotografia je veľmi tmavá – skúste lepšie osvetlenie."))
        elif brightness > float(c["max_brightness"]):
            issues.append(PrecheckIssue("exposure", "warn",
                                        "Fotografia je presvetlená – skúste iný uhol voči slnku."))

    # 2. Is the after photo even an outdoor scene? (CLIP, ~0.1 s)
    if gate is not None and gate.available:
        relevance = gate.check(after_path, side="po")
        metrics["relevance"] = relevance.confidence
        metrics["relevance_label"] = relevance.top_label
        if not relevance.relevant:
            issues.append(PrecheckIssue("off_topic", "block", relevance.reason or
                                        "Fotografia nevyzerá ako vonkajšia scéna."))

    # 3. Same place + framing (LoFTR, ~0.3 s)
    if matcher is not None and matcher.available:
        scene = matcher.match(before_path, after_path)
        metrics.update({"same_scene": bool(scene.same_scene), "inliers": int(scene.inliers),
                        "overlap": float(scene.overlap_ratio)})
        if getattr(scene, "failed", False):
            # Predkontrola len radí: zlyhanie porovnania používateľa neobviní,
            # plná analýza ju zopakuje a bez overenia body nepridelí.
            issues.append(PrecheckIssue("not_verifiable", "warn",
                                        "Zhodu miesta sa teraz nepodarilo overiť."))
        elif not scene.same_scene:
            issues.append(PrecheckIssue("scene_mismatch", "block",
                                        "Toto nevyzerá ako to isté miesto – postavte sa tam, "
                                        "odkiaľ ste fotili prvú fotografiu."))
        else:
            overlap = float(scene.overlap_ratio)
            if overlap < float(c["min_overlap"]):
                issues.append(PrecheckIssue("overlap", "block",
                                            "Záber sa prekrýva s prvou fotografiou len čiastočne – "
                                            "zarovnajte sa podľa priehľadnej predlohy."))
            elif overlap < float(c["warn_overlap"]):
                issues.append(PrecheckIssue("overlap", "warn",
                                            "Záber sedí len približne – skúste sa lepšie zarovnať s predlohou."))

            if scene.homography is not None:
                geometry = _decompose_homography(scene.homography)
                metrics.update(geometry)
                scale, rotation = geometry["scale"], geometry["rotation_deg"]
                if scale and scale < float(c["min_scale"]):
                    issues.append(PrecheckIssue("distance", "block",
                                                "Stojíte bližšie ako pri prvej fotografii – "
                                                "odstúpte kúsok dozadu."))
                elif scale > float(c["max_scale"]):
                    issues.append(PrecheckIssue("distance", "block",
                                                "Stojíte ďalej ako pri prvej fotografii – "
                                                "podíďte bližšie."))
                if abs(rotation) > float(c["max_rotation_deg"]):
                    issues.append(PrecheckIssue("rotation", "block",
                                                f"Telefón je natočený o {abs(rotation):.0f}° – "
                                                "vyrovnajte ho podľa predlohy."))
                elif abs(rotation) > float(c["warn_rotation_deg"]):
                    issues.append(PrecheckIssue("rotation", "warn",
                                                "Telefón je mierne natočený oproti prvej fotografii."))
                if geometry["perspective"] > float(c["max_perspective"]):
                    issues.append(PrecheckIssue("perspective", "warn",
                                                "Fotíte z iného uhla než prvú fotografiu – "
                                                "skúste rovnaký pohľad."))
    else:
        issues.append(PrecheckIssue("not_verifiable", "warn",
                                    "Zhodu miesta sa nepodarilo overiť."))

    # 4. Paint-over / flat-fill indicator (reuses the alignment, ~0.2 s).
    if matcher is not None and matcher.available and not any(i.code == "scene_mismatch" for i in issues):
        try:
            from .hybrid_signals import aligned_diff_ratio
        except ImportError:
            from hybrid_signals import aligned_diff_ratio
        diff = aligned_diff_ratio(matcher, before_path, after_path)
        if diff.available:
            metrics["flat_fill"] = diff.flat_fill_ratio
            metrics["change_ratio"] = diff.change_ratio
            if diff.flat_fill_ratio > float(c["max_flat_fill"]):
                issues.append(PrecheckIssue("tamper", "block",
                                            "Fotografia vyzerá upravovaná (jednoliata vyplnená plocha). "
                                            "Nahrajte pôvodnú fotografiu z fotoaparátu."))

    blocking = [i for i in issues if i.severity == "block"]
    warnings = [i for i in issues if i.severity == "warn"]
    return PrecheckResult(
        ok=not blocking,
        retake_recommended=bool(blocking) or len(warnings) >= 2,
        issues=issues,
        metrics=metrics,
        elapsed_ms=round((perf_counter() - started) * 1000.0, 1),
    )
