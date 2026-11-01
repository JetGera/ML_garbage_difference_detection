"""CLIP relevance method for the launcher.

Wraps the zero-shot CLIP relevance gate (launcher.relevance) as a selectable
method so it can be inspected on a before/after pair from the Tkinter GUI.

Unlike the cleaning-assessment methods, this does not segment or score cleanup;
it reports whether each photo is a plausible outdoor scene with litter (vs a
screenshot / selfie / interior / …). It is the first-line spam filter that also
runs automatically inside the API before analysis.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

try:
    from ..core import AnalysisResult
    from ..methods import get_method_spec
    from ..relevance import RelevanceGate, RelevanceResult
    from ..scene_match import SceneMatcher
    from ..utils.io_utils import pair_folder_name, save_artifact_images
    from ..utils.viz_utils import annotate_panel, compose_panel_grid
except ImportError:
    from core import AnalysisResult
    from methods import get_method_spec
    from relevance import RelevanceGate, RelevanceResult
    from scene_match import SceneMatcher
    from utils.io_utils import pair_folder_name, save_artifact_images
    from utils.viz_utils import annotate_panel, compose_panel_grid


class ClipRelevanceRunner:
    def __init__(
        self,
        method_id: str,
        device: str = "auto",
        force_cpu: bool = False,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        min_relevant_prob: float = 0.5,
        uncertain_margin: float = 0.15,
        on_uncertain: str = "relevant",
        **_: object,
    ) -> None:
        self.method_id = method_id
        self.spec = get_method_spec(method_id)
        self.device = device
        self.force_cpu = force_cpu
        self.gate = RelevanceGate(
            model_name=model_name,
            pretrained=pretrained,
            device="cpu" if force_cpu else device,
            min_relevant_prob=min_relevant_prob,
            uncertain_margin=uncertain_margin,
            on_uncertain=on_uncertain,
        )
        self.scene_matcher = SceneMatcher()

    @property
    def label(self) -> str:
        return self.spec.label

    def analyze(self, before_path: str | Path, after_path: str | Path) -> AnalysisResult:
        before = Path(before_path)
        after = Path(after_path)

        if not self.gate.available:
            raise RuntimeError(
                "CLIP relevance gate is unavailable: install open_clip_torch and "
                "ensure the model weights can be downloaded (first run needs internet)."
            )

        before_res = self.gate.check(before, side="pred")
        after_res = self.gate.check(after, side="po")
        photos_relevant = bool(before_res.relevant and after_res.relevant)

        scene = self.scene_matcher.match(before, after)
        same_scene = bool(scene.same_scene) if scene.available else True
        # Pair is relevant only if both photos are on-topic AND same location.
        pair_relevant = photos_relevant and same_scene

        before_img = self._read_color_image(before)
        after_img = self._read_color_image(after)
        before_panel = self._annotate(before_img, "PRED", before_res)
        after_panel = self._annotate(after_img, "PO", after_res)
        preview = compose_panel_grid(
            [before_panel, after_panel],
            cell_width=640,
            cell_height=640,
            max_width=1400,
            max_height=760,
            columns=2,
        )

        results_root = Path(__file__).resolve().parent.parent.parent / "results"
        safe_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = results_root / self.method_id / f"{safe_stamp}__{pair_folder_name(before, after)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = save_artifact_images(
            output_dir,
            {"before_panel": before_panel, "after_panel": after_panel, "preview": preview},
        )

        metrics = {
            "analysis_mode": "clip_relevance_pair",
            "model": self.gate.status.get("model"),
            "device_used": self.gate.status.get("device"),
            "force_cpu": bool(self.force_cpu),
            "pair_relevant": pair_relevant,
            "photos_relevant": photos_relevant,
            "before_relevant": bool(before_res.relevant),
            "after_relevant": bool(after_res.relevant),
            "before_confidence": round(float(before_res.confidence), 6),
            "after_confidence": round(float(after_res.confidence), 6),
            "before_margin": round(float(before_res.margin), 6),
            "after_margin": round(float(after_res.margin), 6),
            "before_top_label": before_res.top_label,
            "after_top_label": after_res.top_label,
            "before_uncertain": bool(before_res.uncertain),
            "after_uncertain": bool(after_res.uncertain),
            "before_scores": before_res.scores,
            "after_scores": after_res.scores,
            # Scene-consistency (LoFTR/SIFT): same location?
            "scene_available": bool(scene.available),
            "scene_backend": scene.backend,
            "same_scene": same_scene,
            "scene_uncertain": bool(scene.uncertain),
            "scene_inliers": int(scene.inliers),
            "scene_good_matches": int(scene.good_matches),
            "scene_inlier_ratio": round(float(scene.inlier_ratio), 4),
            "scene_overlap_ratio": round(float(scene.overlap_ratio), 4),
            "scene_keypoints_before": int(scene.keypoints_before),
            "scene_keypoints_after": int(scene.keypoints_after),
            "scene_homography": scene.homography,
            # A convenience 0..1 signal (min of the two confidences) so the
            # verdict/aggregation layers have something monotonic to read.
            "relevance_score": round(min(float(before_res.confidence), float(after_res.confidence)), 6),
        }

        verdict_sk = "relevantný" if pair_relevant else "nerelevantný"
        scene_sk = (
            "to isté miesto" if same_scene else "iné miesto / iný záber"
        ) if scene.available else "neoverené"
        summary = (
            f"Relevancia páru: {verdict_sk} (foto: {'áno' if photos_relevant else 'nie'}, "
            f"miesto: {scene_sk}). "
            f"Pred: {before_res.top_label} ({before_res.confidence * 100:.0f} %), "
            f"po: {after_res.top_label} ({after_res.confidence * 100:.0f} %)."
        )
        reason = before_res.reason or after_res.reason or scene.reason
        preview_text = (
            f"Model: {self.gate.status.get('model')} | Zariadenie: {self.gate.status.get('device')}\n"
            f"PRED: {'relevantné' if before_res.relevant else 'NERELEVANTNÉ'} "
            f"({before_res.top_label}, conf {before_res.confidence:.3f}, margin {before_res.margin:+.3f})\n"
            f"PO:   {'relevantné' if after_res.relevant else 'NERELEVANTNÉ'} "
            f"({after_res.top_label}, conf {after_res.confidence:.3f}, margin {after_res.margin:+.3f})\n"
            f"Miesto ({scene.backend.upper()}): {scene_sk} "
            f"(inliers {scene.inliers}/{scene.good_matches}, overlap {scene.overlap_ratio:.2f})\n"
            f"Pár: {verdict_sk.upper()}"
            + (f"\nDôvod: {reason}" if reason else "")
        )

        return AnalysisResult(
            method_id=self.method_id,
            method_name=self.label,
            summary=summary,
            metrics=metrics,
            before_path=before,
            after_path=after,
            preview_text=preview_text,
            preview_image_path=artifacts["preview"],
            artifacts=artifacts,
        )

    def _read_color_image(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read image: {path}")
        return image

    @staticmethod
    def _ascii(text: str) -> str:
        # cv2.putText (Hershey fonts) cannot render Slovak diacritics; fold to
        # ASCII so overlay labels don't turn into "??". Full Slovak text stays
        # in metrics / preview_text.
        import unicodedata
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

    def _annotate(self, image: np.ndarray, side: str, res: RelevanceResult) -> np.ndarray:
        status = "RELEVANTNE" if res.relevant else "NERELEVANTNE"
        label = self._ascii(f"{side}: {status}  {res.top_label} {res.confidence * 100:.0f}%")
        panel = annotate_panel(image, label)
        color = (60, 190, 60) if res.relevant else (60, 60, 220)  # BGR: green / red
        cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), color, 6)
        return panel
