"""Hybrid cleanup score.

Data-driven fusion (see AI/hybrid_plan.md + experiments.md 2026-07-27):
  score = w_ya·yolo_area_removal + w_dd·dirty_delta + w_cl·clip_litter_delta
  anti-tamper veto: if flat_fill_ratio > τ → score ×= veto_factor (paint-over).

Change-detection (ChangeFormer / aligned-diff) is intentionally NOT in the
score — on 39 hard negatives it had AUC < 0.5 (measures scene change, not
litter removal). The aligned-diff pass is still run, but only for its flat_fill
anti-tamper sub-signal. yolo_count is dropped (noisy under viewpoint change).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    from ..core import AnalysisResult
    from ..methods import get_method_spec
    from ..shared_models import get_relevance_gate, get_scene_matcher
    from ..hybrid_signals import aligned_diff_ratio, clip_litter_delta, litter_fov_coverage, match_brightness
    from ..hybrid_fusion import FUSION_CONFIG, fuse
    from ..result_preview import build_result_preview
    from ..copymove import copymove_group, litter_region_in_after
except ImportError:
    from core import AnalysisResult
    from methods import get_method_spec
    from shared_models import get_relevance_gate, get_scene_matcher
    from hybrid_signals import aligned_diff_ratio, clip_litter_delta, litter_fov_coverage, match_brightness
    from hybrid_fusion import FUSION_CONFIG, fuse
    from result_preview import build_result_preview
    from copymove import copymove_group, litter_region_in_after


logger = logging.getLogger(__name__)


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


class HybridRunner:
    def __init__(self, method_id: str, device: str = "auto", force_cpu: bool = False, **_: object) -> None:
        self.method_id = method_id
        self.spec = get_method_spec(method_id)
        self.device = "cpu" if force_cpu else device
        self.force_cpu = force_cpu
        self._yolo = None
        self._eff = None
        self._matcher = None
        self._gate = None
        self.last_signals: dict | None = None  # for evaluation scripts

    @property
    def label(self) -> str:
        return self.spec.label

    def _ensure(self):
        if self._yolo is not None:
            return
        try:
            from ..runners import create_runner
        except ImportError:
            from runners import create_runner
        self._yolo = create_runner("yolo26_seg", device=self.device, force_cpu=self.force_cpu)
        self._eff = create_runner("efficientnet", device=self.device, force_cpu=self.force_cpu)
        self._eff.save_previews = False  # hybrid berie z EfficientNet len metriky
        # Shared with the API gates and the precheck method — one CLIP/LoFTR
        # per process instead of one per consumer.
        self._matcher = get_scene_matcher(device=self.device)
        self._gate = get_relevance_gate(device=self.device)

    def inspect_image(self, image_path: str | Path) -> dict:
        """Detector-only pass on a single frame, delegated to the YOLO runner.

        The hybrid is the shipped method, so the capture-time "is there any litter
        here?" check has to be answerable through it — otherwise the warning would
        only work for a method nobody runs in production.
        """
        self._ensure()
        return self._yolo.inspect_image(image_path)

    def analyze(self, before_path: str | Path, after_path: str | Path) -> AnalysisResult:
        self._ensure()
        before, after = Path(before_path), Path(after_path)

        # The three signal groups are independent, so they run concurrently:
        # each spends part of its time on CPU (image loading, mask/SSIM work)
        # and part on GPU, and the waits overlap. Every group is deterministic,
        # so the numbers are identical to running them one after another. All
        # LoFTR use stays inside one task — sharing that module across threads
        # would not be safe.
        from concurrent.futures import ThreadPoolExecutor

        # Voliteľné (FUSION_CONFIG["after_brightness_match"]): detektor dostane kópiu
        # fotografie „po“ s jasom fotografie „pred“; ostatné signály pôvodnú.
        detector_after = after
        brightness_mode = FUSION_CONFIG.get("after_brightness_match")
        if brightness_mode:
            import tempfile
            matched = match_brightness(after, before, Path(tempfile.mkdtemp(prefix="hybrid_bm_")) / f"{after.stem}.jpg",
                                       mode=str(brightness_mode))
            detector_after = matched or after

        def _yolo_task():
            return self._yolo.analyze(before, detector_after)

        def _efficientnet_task():
            return self._eff.analyze(before, after).metrics

        def _scene_task():
            diff = aligned_diff_ratio(self._matcher, before, after)
            scene_match = self._matcher.match(before, after)
            litter = clip_litter_delta(self._gate, before, after)
            return diff, scene_match, litter

        with ThreadPoolExecutor(max_workers=3) as pool:
            yolo_future = pool.submit(_yolo_task)
            eff_future = pool.submit(_efficientnet_task)
            scene_future = pool.submit(_scene_task)
            yres = yolo_future.result()
            em = eff_future.result()
            ad, scene, ld = scene_future.result()

        # Zlyhané porovnanie miesta nesmie prejsť ako „to isté miesto“ (predtým
        # same_scene=True pri nedostupnom výsledku). Chyba sa ohlási a analýzu treba zopakovať.
        if getattr(scene, "failed", False):
            raise RuntimeError("Zhodu miesta sa nepodarilo overiť.")

        ym = yres.metrics
        bc, ac = int(ym["before_instance_count"]), int(ym["after_instance_count"])
        ba, aa = int(ym["before_mask_area_px"]), int(ym["after_mask_area_px"])
        # Úbytok sa počíta z podielu plochy záberu, nie z pixelov: snímky „pred“ a „po“
        # môžu mať rôzne rozlíšenie (napr. 1024×781 a 2048×2048) a rovnaký odpad by
        # na väčšej snímke vyzeral ako viac odpadu.
        br = float(ym.get("before_mask_area_ratio", 0.0))
        ar = float(ym.get("after_mask_area_ratio", 0.0))
        if br > 0:
            yolo_area_removal = _clamp01((br - ar) / br)
        else:
            yolo_area_removal = _clamp01((ba - aa) / ba) if ba > 0 else 0.0
        yolo_count_removal = _clamp01((bc - ac) / bc) if bc > 0 else 0.0

        dirty_signed = float(em.get("before_dirty_prob", 0.0)) - float(em.get("after_dirty_prob", 0.0))
        clip_signed = (ld.before_litter - ld.after_litter) if ld.available else 0.0
        flat_fill = _clamp01(ad.flat_fill_ratio) if ad.available else 0.0

        # Needs the YOLO masks, and reuses the alignment cached by the scene task.
        fov = litter_fov_coverage(self._matcher, before, after, yres.artifacts.get("before_masks"))

        signals = {
            "yolo_area_removal": yolo_area_removal,
            "yolo_count_removal": yolo_count_removal,
            "before_inst": bc,
            "before_conf": float(ym.get("before_mean_confidence", 0.0)),
            "before_area_ratio": float(ym.get("before_mask_area_ratio", 0.0)),
            "dirty_signed": dirty_signed,
            "clip_signed": float(clip_signed),
            "flat_fill": flat_fill,
            "overlap": float(ad.overlap_ratio) if ad.available else 0.0,
            "fov_coverage": fov,
            "same_scene": bool(scene.same_scene) if scene.available else True,
        }
        if FUSION_CONFIG.get("copymove_veto_min_group") is not None and signals["same_scene"]:
            region = litter_region_in_after(self._matcher, before, after, yres.artifacts.get("before_masks"))
            signals["copymove_group"] = copymove_group(after, region) if region is not None else 0
        self.last_signals = dict(signals)
        fused = fuse(signals)
        score, verdict, reasons = fused.score, fused.verdict, fused.reasons

        metrics = {
            "analysis_mode": "hybrid",
            "cleanup_score": score,
            "hybrid_verdict": verdict,
            "scene_mismatch": bool(fused.scene_mismatch),
            "sig_same_scene": signals["same_scene"],
            "sig_scene_inliers": int(scene.inliers),
            "no_evidence": bool(fused.no_evidence),
            "suspected_tampering": bool(fused.suspected_tampering),
            "uncorroborated": bool(fused.uncorroborated),
            "worsened": bool(fused.worsened),
            "out_of_frame": bool(fused.out_of_frame),
            "sig_fov_coverage": fov,
            "confidence_factor": fused.conf_factor,
            "sig_yolo_area_removal": round(yolo_area_removal, 4),
            "sig_yolo_count_removal": round(yolo_count_removal, 4),
            "sig_dirty_signed": round(dirty_signed, 4),
            "sig_clip_signed": round(float(clip_signed), 4),
            "sig_flat_fill": round(flat_fill, 4),
            "sig_copymove_group": signals.get("copymove_group"),
            "sig_before_confidence": round(signals["before_conf"], 4),
            "sig_before_area_ratio": round(signals["before_area_ratio"], 6),
            "before_instance_count": bc,
            "after_instance_count": ac,
            "before_mask_area_px": ba,
            "after_mask_area_px": aa,
            "weights": {k: FUSION_CONFIG[k] for k in ("w_yolo_area", "w_dirty", "w_clip")},
            "hybrid_reasons": reasons,
        }

        flags = []
        if fused.scene_mismatch:
            flags.append("iné miesto")
        if fused.no_evidence:
            flags.append("bez dôkazu o odpade")
        if fused.out_of_frame:
            flags.append("odpad mimo záberu 'po'")
        if fused.suspected_tampering:
            flags.append("⚠ podozrenie na manipuláciu")
        if fused.uncorroborated:
            flags.append("nepotvrdené celkovým vzhľadom")
        summary = (
            f"Skóre {score * 100:.0f}/100, výsledok: "
            f"{ {'cleaned': 'upratané', 'partially_cleaned': 'čiastočne upratané'}.get(verdict, 'neupratané') }"
            + (f" ({', '.join(flags)})" if flags else "")
            + f". Úbytok plochy odpadu {yolo_area_removal * 100:.0f} %, "
              f"zmena znečistenia {dirty_signed * 100:+.0f} %."
        )
        preview_text = (
            f"Score: {score:.3f} ({verdict})\n"
            f"yolo_area_removal={yolo_area_removal:.3f} (conf={signals['before_conf']:.3f}, "
            f"x{fused.conf_factor:.2f}) dirty={dirty_signed:+.3f} clip={clip_signed:+.3f}\n"
            f"flat_fill={flat_fill:.3f}"
            + ("\nFLAGS: " + ", ".join(flags) if flags else "")
        )

        # Obrázok pre používateľa: zelený odstránený a červený zostávajúci odpad
        # na fotografii pred upratovaním (launcher/result_preview.py). Pri chybe
        # zostane pôvodný náhľad detektora — výsledok analýzy tým netrpí.
        artifacts = dict(yres.artifacts)
        preview_path = yres.preview_image_path
        try:
            result_image = build_result_preview(
                before, after, artifacts.get("before_masks"), artifacts.get("after_masks"),
                self._matcher, Path(yres.preview_image_path).parent / "result.jpg",
            )
            if result_image is not None:
                artifacts["result"] = result_image
                preview_path = result_image
        except Exception as exc:  # noqa: BLE001 — náhľad nesmie zhodiť analýzu
            logger.warning("Result preview failed: %s", exc)

        return AnalysisResult(
            method_id=self.method_id,
            method_name=self.label,
            summary=summary,
            metrics=metrics,
            before_path=before,
            after_path=after,
            preview_text=preview_text,
            preview_image_path=preview_path,
            artifacts=artifacts,
        )
