"""GUI wrapper around the fast pre-flight check (launcher/precheck.py).

Lets the pre-flight logic be inspected on any pair from the Tkinter launcher —
including the 50% overlay the capture screen shows the user, so the alignment
feedback can be judged visually next to the numbers.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from unicodedata import normalize

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

try:
    from ..core import AnalysisResult
    from ..methods import get_method_spec
    from ..precheck import PRECHECK_CONFIG, run_precheck
    from ..shared_models import get_relevance_gate, get_scene_matcher
    from ..utils.io_utils import pair_folder_name, save_artifact_images
    from ..utils.viz_utils import annotate_panel, compose_panel_grid
except ImportError:
    from core import AnalysisResult
    from methods import get_method_spec
    from precheck import PRECHECK_CONFIG, run_precheck
    from shared_models import get_relevance_gate, get_scene_matcher
    from utils.io_utils import pair_folder_name, save_artifact_images
    from utils.viz_utils import annotate_panel, compose_panel_grid


def _ascii(text: str) -> str:
    # cv2.putText (Hershey fonts) cannot render Slovak diacritics.
    return normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


class PrecheckRunner:
    def __init__(self, method_id: str, device: str = "auto", force_cpu: bool = False, **_: object) -> None:
        self.method_id = method_id
        self.spec = get_method_spec(method_id)
        self.device = "cpu" if force_cpu else device
        self._matcher = None
        self._gate = None

    @property
    def label(self) -> str:
        return self.spec.label

    def _ensure(self):
        # Shared singletons: a GUI/API warm-up of these is then actually reused
        # here, instead of this runner loading its own copies.
        if self._matcher is None:
            self._matcher = get_scene_matcher(device=self.device)
            self._gate = get_relevance_gate(device=self.device)

    def analyze(self, before_path: str | Path, after_path: str | Path) -> AnalysisResult:
        self._ensure()
        before, after = Path(before_path), Path(after_path)
        result = run_precheck(before, after, matcher=self._matcher, gate=self._gate)

        before_img = cv2.imread(str(before))
        after_img = cv2.imread(str(after))
        if before_img is None or after_img is None:
            raise ValueError("Failed to read the image pair")

        # The 50% overlay is what the capture screen shows: before ghosted over
        # the live camera. Rendering it here makes misalignment obvious.
        before_resized = cv2.resize(before_img, (after_img.shape[1], after_img.shape[0]))
        overlay = cv2.addWeighted(after_img, 0.5, before_resized, 0.5, 0)

        status = "OK" if result.ok else "PREFOTIT"
        colour = (60, 190, 60) if result.ok else (60, 60, 220)  # BGR green / red
        panels = [
            annotate_panel(before_img, "PRED (predloha)"),
            annotate_panel(after_img, "PO (nova fotka)"),
            annotate_panel(overlay, "PREKRYTIE 50% - zarovnanie"),
            annotate_panel(self._issue_panel(after_img.shape, result), f"VYSLEDOK: {status}"),
        ]
        cv2.rectangle(panels[3], (0, 0), (panels[3].shape[1] - 1, panels[3].shape[0] - 1), colour, 8)
        preview = compose_panel_grid(panels, cell_width=640, cell_height=480,
                                     max_width=1500, max_height=1100, columns=2)

        results_root = Path(__file__).resolve().parent.parent.parent / "results"
        output_dir = results_root / self.method_id / f"{datetime.now():%Y%m%d_%H%M%S}__{pair_folder_name(before, after)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = save_artifact_images(output_dir, {"overlay_50": overlay, "preview": preview})

        metrics = {
            "analysis_mode": "precheck",
            "ok": bool(result.ok),
            "retake_recommended": bool(result.retake_recommended),
            "elapsed_ms": result.elapsed_ms,
            "issue_codes": [i.code for i in result.issues],
            "issues": [{"code": i.code, "severity": i.severity, "message": i.message} for i in result.issues],
            "thresholds": dict(PRECHECK_CONFIG),
            **{f"m_{k}": v for k, v in result.metrics.items()},
        }
        summary = ("Fotografia je v poriadku." if result.ok
                   else f"Odporúčam prefotiť: {result.primary_message}")
        preview_text = "\n".join(
            [f"Výsledok: {'OK' if result.ok else 'PREFOTIŤ'}  ({result.elapsed_ms:.0f} ms)",
             f"Metriky: {result.metrics}"]
            + [f"[{i.severity}] {i.code}: {i.message}" for i in result.issues]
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

    def _issue_panel(self, shape, result) -> np.ndarray:
        panel = np.full((shape[0], shape[1], 3), 30, dtype=np.uint8)
        lines = [f"{'OK - fotku mozno odoslat' if result.ok else 'PREFOTIT'}",
                 f"cas: {result.elapsed_ms:.0f} ms", ""]
        for key in ("same_scene", "overlap", "scale", "rotation_deg", "sharpness", "relevance", "flat_fill"):
            if key in result.metrics:
                lines.append(f"{key}: {result.metrics[key]}")
        if result.issues:
            lines.append("")
            lines.extend(f"[{i.severity}] {_ascii(i.message)}" for i in result.issues)
        y = 60
        for line in lines:
            for chunk in [line[i:i + 46] for i in range(0, max(len(line), 1), 46)]:
                cv2.putText(panel, _ascii(chunk), (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
                y += 34
        return panel
