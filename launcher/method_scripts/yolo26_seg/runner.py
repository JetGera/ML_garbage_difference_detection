"""Yolo26SegRunner: analyze before/after pairs, train on TACO, export TACO dataset."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import YOLO26_SEG_CONFIG, get_effective_config
from .inference import run_predict
from .postprocess import InstancePostprocessor
from .types import _SimpleResult
from .viz import (
    build_diff_preview,
    build_mask_canvas_and_union,
    build_overlay,
    compose_preview,
)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from ...core import AnalysisResult
    from ...methods import get_method_spec
    from ...utils.io_utils import sanitize_folder_component, write_image
except ImportError:
    from core import AnalysisResult
    from methods import get_method_spec
    from utils.io_utils import sanitize_folder_component, write_image


class Yolo26SegRunner:
    def __init__(
        self,
        method_id: str,
        device: str = "auto",
        force_cpu: bool = False,
        model_name: str | None = None,
        weights_path: str | Path | None = None,
        class_filter: list[int | str] | None = None,
        dataset_root: str | Path | None = None,
        prepare_taco_export: bool = bool(YOLO26_SEG_CONFIG["prepare_taco_export"]),
        inference_profile: str | None = None,
    ):
        self.method_id = method_id
        self.spec = get_method_spec(method_id)
        self.device = device
        self.force_cpu = force_cpu
        self.model_name = model_name or str(YOLO26_SEG_CONFIG["model_name"])
        self.weights_path = Path(weights_path) if weights_path is not None else Path(YOLO26_SEG_CONFIG["weights_path"])
        self.class_filter = class_filter if class_filter is not None else YOLO26_SEG_CONFIG["class_filter"]
        self.dataset_root = Path(dataset_root) if dataset_root is not None else Path(YOLO26_SEG_CONFIG["dataset_root"])
        self.dataset_export_root = self.dataset_root / str(YOLO26_SEG_CONFIG["dataset_export_subdir"])
        self.dataset_annotations_path = self._resolve_taco_annotations_path()
        self.dataset_single_class_name = str(YOLO26_SEG_CONFIG["dataset_single_class_name"])
        self.prepare_taco_export = bool(prepare_taco_export)
        self.dataset_yaml_path = self.dataset_export_root / "data.yaml"
        self.inference_profile = inference_profile
        self._model = None
        self._model_source = None
        self._taco_export_state: dict[str, Any] | None = None

    @property
    def label(self) -> str:
        return self.spec.label

    # ------------------------------------------------------------------
    # Public: analyze
    # ------------------------------------------------------------------

    def inspect_image(self, image_path: str | Path) -> dict:
        """Detector-only pass over a single frame.

        Exists so the app can say "no litter found here" while the user is still
        standing on the spot, instead of after the cleanup is finished: 57% of the
        hybrid's misses are scenes where the detector found nothing in `before`
        (AI/experiments.md), and the evidence gate then answers `not_cleaned`.

        Returns exactly the three quantities the evidence gate consumes, computed
        the same way as in `analyze`, so the warning shown at capture time and the
        verdict produced later cannot contradict each other.
        """
        if YOLO is None:
            raise RuntimeError("ultralytics is not installed in the active environment")

        image = self._read_color_image(Path(image_path))
        model = self._load_model()
        device_used = self._resolve_device()
        class_ids = self._resolve_class_ids(model)
        cfg = get_effective_config(self.inference_profile)
        postprocessor = InstancePostprocessor(cfg)

        result, inference_ms, _ = self._run_predict(
            model, image, device_used, class_ids, cfg, postprocessor
        )
        summary = self._summarize_prediction(image, result, inference_ms, "before", cfg)

        mask_area_px = int(summary["mask_area_px"])
        area = int(image.shape[0] * image.shape[1])
        return {
            "instance_count": int(summary["instance_count"]),
            "mean_confidence": round(float(summary["mean_confidence"]), 6),
            "mask_area_px": mask_area_px,
            "mask_area_ratio": round(mask_area_px / max(area, 1), 6),
            "inference_ms": float(inference_ms),
        }

    def analyze(self, before_path: str | Path, after_path: str | Path) -> AnalysisResult:
        if YOLO is None:
            raise RuntimeError("ultralytics is not installed in the active environment")

        taco_state = (
            self._ensure_taco_yolo_export()
            if self.prepare_taco_export
            else self._build_taco_export_state(dry_run=True)
        )

        before = Path(before_path)
        after = Path(after_path)
        before_img = self._read_color_image(before)
        after_img = self._read_color_image(after)

        model = self._load_model()
        device_used = self._resolve_device()
        class_ids = self._resolve_class_ids(model)
        cfg = get_effective_config(self.inference_profile)
        postprocessor = InstancePostprocessor(cfg)

        before_result, before_ms, before_tc = self._run_predict(model, before_img, device_used, class_ids, cfg, postprocessor)
        after_result, after_ms, after_tc = self._run_predict(model, after_img, device_used, class_ids, cfg, postprocessor)
        _, before_upscale = self._upscale_scale(before_img, cfg)
        _, after_upscale = self._upscale_scale(after_img, cfg)

        before_summary = self._summarize_prediction(before_img, before_result, before_ms, "before", cfg)
        after_summary = self._summarize_prediction(after_img, after_result, after_ms, "after", cfg)
        has_any = bool(before_summary["instance_count"] or after_summary["instance_count"])
        diff_preview = build_diff_preview(before_img, after_img, cfg)

        preview = compose_preview(
            before_img=before_img,
            after_img=after_img,
            before_overlay=before_summary["overlay"],
            after_overlay=after_summary["overlay"],
            diff_preview=diff_preview,
            has_any_detections=has_any,
            cfg=cfg,
        )

        output_dir = self._prepare_output_dir(before, after)
        artifacts = self._save_artifacts(
            output_dir=output_dir,
            before_overlay=before_summary["overlay"],
            after_overlay=after_summary["overlay"],
            before_mask_canvas=before_summary["mask_canvas"],
            after_mask_canvas=after_summary["mask_canvas"],
            preview=preview,
        )

        before_mask_area = int(before_summary["mask_area_px"])
        after_mask_area = int(after_summary["mask_area_px"])
        before_area = int(before_img.shape[0] * before_img.shape[1])
        after_area = int(after_img.shape[0] * after_img.shape[1])
        before_ratio = before_mask_area / max(before_area, 1)
        after_ratio = after_mask_area / max(after_area, 1)

        metrics = {
            "analysis_mode": "yolo26_seg_pair",
            "model_name": self.model_name,
            "model_source": str(self._resolve_model_source()),
            "device_requested": self.device,
            "device_used": device_used,
            "force_cpu": bool(self.force_cpu),
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
            "inference_profile": cfg.get("inference_profile", "default"),
            "image_size": int(cfg["image_size"]),
            "confidence_threshold": float(cfg["confidence_threshold"]),
            "iou_threshold": float(cfg["iou_threshold"]),
            "tile_inference_mode": str(cfg["tile_inference_mode"]),
            "tile_size": int(cfg["tile_size"]),
            "tile_overlap_ratio": float(cfg["tile_overlap_ratio"]),
            "before_tile_count": int(before_tc),
            "after_tile_count": int(after_tc),
            "min_inference_image_side": int(cfg.get("min_inference_image_side", 1920)),
            "before_inference_upscale": float(before_upscale),
            "after_inference_upscale": float(after_upscale),
            "selected_class_count": len(class_ids or []),
            "selected_class_ids": class_ids or [],
            "taco_dataset_root": str(self.dataset_root),
            "taco_annotations_path": str(self.dataset_annotations_path),
            "taco_export_root": str(self.dataset_export_root),
            "taco_data_yaml": str(self.dataset_yaml_path),
            "taco_source_images": int(taco_state.get("source_images", 0)),
            "taco_exported_images": int(taco_state.get("exported_images", 0)),
            "taco_exported_labels": int(taco_state.get("exported_labels", 0)),
            "taco_skipped_missing_images": int(taco_state.get("missing_images", 0)),
            "taco_skipped_invalid_polygons": int(taco_state.get("invalid_polygons", 0)),
            "before_instance_count": int(before_summary["instance_count"]),
            "after_instance_count": int(after_summary["instance_count"]),
            "instance_count_total": int(before_summary["instance_count"] + after_summary["instance_count"]),
            "before_mask_area_px": before_mask_area,
            "after_mask_area_px": after_mask_area,
            "before_mask_area_ratio": round(before_ratio, 6),
            "after_mask_area_ratio": round(after_ratio, 6),
            "mask_area_delta_px": after_mask_area - before_mask_area,
            "mask_area_delta_ratio": round(after_ratio - before_ratio, 6),
            "before_bbox_area_px": int(before_summary["bbox_area_px"]),
            "after_bbox_area_px": int(after_summary["bbox_area_px"]),
            "before_mean_confidence": round(float(before_summary["mean_confidence"]), 6),
            "after_mean_confidence": round(float(after_summary["mean_confidence"]), 6),
            "before_inference_ms": round(float(before_ms), 3),
            "after_inference_ms": round(float(after_ms), 3),
            "inference_ms_total": round(float(before_ms + after_ms), 3),
        }

        model_source_str = metrics.get("model_source", "unknown")
        model_source_name = Path(model_source_str).name if model_source_str else "unknown"
        preview_text = (
            f"Model: {model_source_name} | Device: {device_used} | Profile: {cfg.get('inference_profile', 'default')}\n"
            f"Tiles: before={before_tc}, after={after_tc} | Overlap: {cfg['tile_overlap_ratio']}\n"
            f"Before: {metrics['before_instance_count']} instances, {before_mask_area}px\n"
            f"After: {metrics['after_instance_count']} instances, {after_mask_area}px\n"
            f"Mask area delta ratio: {metrics['mask_area_delta_ratio']:.6f}"
        )

        return AnalysisResult(
            method_id=self.method_id,
            method_name=self.label,
            summary="YOLO26 segmentation inference on a before/after pair.",
            metrics=metrics,
            before_path=before,
            after_path=after,
            preview_text=preview_text,
            preview_image_path=artifacts["preview"],
            artifacts=artifacts,
        )

    # ------------------------------------------------------------------
    # Internal: predict + postprocess
    # ------------------------------------------------------------------

    def _run_predict(
        self,
        model,
        image: np.ndarray,
        device: str,
        class_ids: list[int] | None,
        cfg: dict,
        postprocessor: InstancePostprocessor,
    ) -> tuple[_SimpleResult, float, int]:
        result, elapsed_ms, tile_count = run_predict(model, image, device, class_ids, cfg)
        # The image is passed so postprocessing can judge instance texture, not
        # just geometry (large flat blobs of grass/asphalt are not litter).
        result = postprocessor.run(result, image.shape[:2], image=image)
        if os.environ.get("YOLO26_SAM_UNION"):  # experiment P48, predvolene vypnuté
            from .sam_refine import maybe_union
            result = maybe_union(result, image, device)
        return result, elapsed_ms, tile_count

    def _upscale_scale(self, image: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
        """Return (image, scale) without actually upscaling (for metrics only)."""
        from .inference import _maybe_upscale
        return _maybe_upscale(image, cfg)

    # ------------------------------------------------------------------
    # Internal: model loading + device
    # ------------------------------------------------------------------

    def _read_color_image(self, path: Path) -> np.ndarray:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read image: {path}")
        return image

    def _load_model(self):
        model_source = self._resolve_model_source()
        if self._model is None or self._model_source != model_source:
            logger.info(f"Yolo26SegRunner: Loading model weights: {model_source}")
            # task="segment" обязателен для экспортированных моделей: .onnx и .engine
            # не несут метку задачи, Ultralytics считает их детекцией и масок не отдаёт.
            # Замер 17.09.2026: без этого оба бэкенда давали IoU 0.0 при исправных
            # боксах. Для .pt параметр избыточен, но безвреден — задача та же.
            self._model = YOLO(str(model_source), task="segment")
            self._model_source = model_source
        return self._model

    def _resolve_model_source(self) -> Path | str:
        if self.weights_path is not None and self.weights_path.exists():
            logger.info(f"Yolo26SegRunner: Using weights_path: {self.weights_path}")
            return self.weights_path

        candidate_weights = [
            Path(__file__).resolve().parent.parent.parent.parent / "datasets" / "custom" / "masks_for_training_yolo" / "runs" / "yolo26m_seg_dataset" / "weights" / "best.pt",
            Path(__file__).resolve().parent.parent.parent.parent / "datasets" / "custom" / "masks_for_training_yolo" / "runs" / "yolo26m_seg_custom" / "weights" / "best.pt",
            self.dataset_export_root / "weights" / "best.pt",
            self.dataset_export_root / "weights" / "last.pt",
            self.dataset_export_root / "runs" / "train" / "weights" / "best.pt",
            self.dataset_export_root / "runs" / "train" / "weights" / "last.pt",
        ]
        repo_run_root = self.dataset_root.parent.parent / "runs" / "segment" / "datasets" / "TACO" / "yolo_seg" / "runs"
        for runs_root in [repo_run_root, self.dataset_export_root / "runs"]:
            if runs_root.exists():
                run_dirs = sorted(
                    [p for p in runs_root.iterdir() if p.is_dir()],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for run_dir in run_dirs:
                    candidate_weights.append(run_dir / "weights" / "best.pt")
                    candidate_weights.append(run_dir / "weights" / "last.pt")
        for candidate in candidate_weights:
            if candidate.exists():
                logger.info(f"Yolo26SegRunner: Found candidate weights: {candidate}")
                return candidate

        logger.info(f"Yolo26SegRunner: No candidate weights found, using model_name: {self.model_name}")
        return self.model_name

    def _resolve_device(self) -> str:
        if self.force_cpu:
            return "cpu"
        requested = (self.device or "auto").strip().lower()
        cuda_available = bool(torch is not None and torch.cuda.is_available())
        if requested in {"cpu", "cpu:0"}:
            return "cpu"
        if requested.startswith("cuda"):
            return requested if cuda_available else "cpu"
        if requested == "auto":
            return "cuda" if cuda_available else "cpu"
        return requested

    def _resolve_class_ids(self, model) -> list[int] | None:
        if not self.class_filter:
            return None
        names = getattr(model, "names", {})
        resolved: list[int] = []
        for item in self.class_filter:
            if isinstance(item, int):
                resolved.append(item)
                continue
            needle = str(item).casefold()
            if isinstance(names, dict):
                for class_id, class_name in names.items():
                    if str(class_name).casefold() == needle:
                        resolved.append(int(class_id))
                        break
            else:
                for class_id, class_name in enumerate(names):
                    if str(class_name).casefold() == needle:
                        resolved.append(int(class_id))
                        break
        return sorted(set(resolved)) or None

    # ------------------------------------------------------------------
    # Internal: summarize + viz
    # ------------------------------------------------------------------

    def _summarize_prediction(
        self, image: np.ndarray, result: _SimpleResult, inference_ms: float, side: str, cfg: dict
    ) -> dict[str, Any]:
        # One streaming pass: never materialize a dense [N, H, W] mask stack
        # (a dense dump can hit 200+ instances → gigabytes at photo resolution).
        mask_canvas, mask_area_px, _instance_masks = build_mask_canvas_and_union(image.shape, result)
        overlay = build_overlay(result, image, mask_canvas, cfg)

        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is None:
            box_array = np.empty((0, 4), dtype=np.float32)
            confidences = np.empty((0,), dtype=np.float32)
            class_ids = np.empty((0,), dtype=np.int32)
        else:
            def _np(t):
                if hasattr(t, "detach"):
                    t = t.detach()
                if hasattr(t, "cpu"):
                    t = t.cpu()
                return np.asarray(t)

            box_array = _np(boxes_obj.xyxy)
            confidences = _np(boxes_obj.conf)
            class_ids = _np(boxes_obj.cls)

        bbox_area_px = int(self._sum_box_areas(box_array))
        mean_confidence = float(confidences.mean()) if confidences.size else 0.0

        return {
            "side": side,
            "inference_ms": float(inference_ms),
            "instance_count": int(len(class_ids)),
            "mask_area_px": mask_area_px,
            "bbox_area_px": bbox_area_px,
            "mean_confidence": mean_confidence,
            "overlay": overlay,
            "mask_canvas": mask_canvas,
        }

    def _sum_box_areas(self, box_array: np.ndarray) -> float:
        if box_array.size == 0:
            return 0.0
        widths = np.maximum(0.0, box_array[:, 2] - box_array[:, 0])
        heights = np.maximum(0.0, box_array[:, 3] - box_array[:, 1])
        return float(np.sum(widths * heights))

    # ------------------------------------------------------------------
    # Internal: output paths + artifacts
    # ------------------------------------------------------------------

    def _prepare_output_dir(self, before: Path, after: Path) -> Path:
        results_root = Path(__file__).resolve().parent.parent.parent.parent / "results"
        # Mikrosekundy a PID: pri sekundovej pečiatke zapisovali súbežné behy (pole úloh na
        # klastri, viac modelov na tých istých pároch) do toho istého priečinka a eval_cv
        # potom čítal masku iného modelu (zistené 25.10.2026, P30, páry 1, 10, 11, 13–18).
        safe_stamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}"
        pair_name = self._pair_folder_name(before, after)
        output_dir = results_root / self.method_id / f"{safe_stamp}__{pair_name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _pair_folder_name(self, before: Path, after: Path) -> str:
        bp = before.parent.name.strip() or "pair"
        ap = after.parent.name.strip() or "pair"
        if before.parent == after.parent or bp == ap:
            name = bp
            # В папках 43, 44, 45 по две размеченные пары ('before 1' и 'before 2').
            # Без различения обе писали артефакты в каталог с одним и тем же именем,
            # а при совпадении секунды в метке времени mkdir(exist_ok=True) давал
            # второй паре молча перезаписать маски первой. eval_cv это не задевало
            # (маску он читает сразу после анализа), но сохранённые артефакты и любой
            # разбор постфактум путали пары. Суффикс добавляется ТОЛЬКО в таких папках,
            # имена остальных сцен не меняются.
            befores = [f for f in before.parent.iterdir()
                       if f.is_file() and f.stem.lower().startswith("before")]
            if len(befores) > 1:
                tail = "".join(ch for ch in before.stem if ch.isdigit())
                if tail:
                    name = f"{bp}_pair{tail}"
            return sanitize_folder_component(name)
        return sanitize_folder_component(f"{bp}_and_{ap}")

    def _save_artifacts(
        self,
        output_dir: Path,
        before_overlay: np.ndarray,
        after_overlay: np.ndarray,
        before_mask_canvas: np.ndarray,
        after_mask_canvas: np.ndarray,
        preview: np.ndarray,
    ) -> dict[str, Path]:
        paths = {
            "before_overlay": output_dir / "before_overlay.png",
            "after_overlay": output_dir / "after_overlay.png",
            "before_masks": output_dir / "before_masks.png",
            "after_masks": output_dir / "after_masks.png",
            "preview": output_dir / "preview.png",
        }
        # Overlays are display-only → downscale. Masks stay full-resolution
        # because eval_cv computes IoU against the ground-truth masks from them.
        max_side = int(YOLO26_SEG_CONFIG.get("overlay_artifact_max_side", 1600))
        write_image(paths["before_overlay"], self._downscale_for_display(before_overlay, max_side))
        write_image(paths["after_overlay"], self._downscale_for_display(after_overlay, max_side))
        write_image(paths["before_masks"], before_mask_canvas)
        write_image(paths["after_masks"], after_mask_canvas)
        write_image(paths["preview"], preview)
        return paths

    @staticmethod
    def _downscale_for_display(image: np.ndarray, max_side: int) -> np.ndarray:
        import cv2
        h, w = image.shape[:2]
        scale = min(max_side / max(h, w, 1), 1.0)
        if scale >= 1.0:
            return image
        return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------------
    # Training: TACO
    # ------------------------------------------------------------------

    def train_on_taco(
        self,
        epochs: int | None = None,
        batch: int | None = None,
        project_name: str = "yolo26m_seg_taco",
        imgsz: int | None = None,
        device: str | None = None,
        patience: int | None = None,
        workers: int | None = None,
        cache: str | bool | None = None,
        amp: bool | None = None,
        optimizer: str | None = None,
        lr0: float | None = None,
        weight_decay: float | None = None,
        allow_oom_fallback: bool = True,
        from_pretrained: bool = False,
        initial_weights: str | Path | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        if YOLO is None:
            raise RuntimeError("ultralytics is not installed in the active environment")

        export_state = self._ensure_taco_yolo_export()
        if not self.dataset_yaml_path.exists():
            raise RuntimeError(f"TACO YOLO export is missing: {self.dataset_yaml_path}")

        cfg = YOLO26_SEG_CONFIG
        training_device = device or self._resolve_device()
        training_epochs = int(epochs or cfg["train_epochs"])
        training_batch = max(1, int(batch or cfg["train_batch"]))
        training_imgsz = max(320, int(imgsz or cfg["train_image_size"]))
        training_patience = int(patience or cfg["train_patience"])
        training_workers = max(0, int(cfg["train_workers"] if workers is None else workers))
        training_cache = cfg["train_cache"] if cache is None else cache
        training_amp = bool(cfg["train_amp"] if amp is None else amp)
        training_optimizer = str(optimizer or cfg["train_optimizer"])
        training_lr0 = float(lr0 if lr0 is not None else cfg["train_lr0"])
        training_weight_decay = float(weight_decay if weight_decay is not None else cfg["train_weight_decay"])
        project_dir = self.dataset_export_root / "runs"
        project_dir.mkdir(parents=True, exist_ok=True)

        model_sources: list[str] = []
        if initial_weights is not None:
            model_sources.append(str(initial_weights))
        elif from_pretrained:
            model_sources.append(str(self.model_name))
            if allow_oom_fallback:
                for fb in cfg.get("train_model_fallbacks", []):
                    s = str(fb)
                    if s and s not in model_sources:
                        model_sources.append(s)
        elif self.weights_path is not None and self.weights_path.exists():
            model_sources.append(str(self.weights_path))
        else:
            resolved = self._resolve_model_source()
            model_sources.append(str(resolved) if isinstance(resolved, Path) and resolved.exists() else str(self.model_name))
            if allow_oom_fallback:
                for fb in cfg.get("train_model_fallbacks", []):
                    s = str(fb)
                    if s and s not in model_sources:
                        model_sources.append(s)

        attempts = self._build_train_attempts(model_sources, training_batch, training_imgsz, allow_oom_fallback)
        results = None
        attempt_used: dict[str, Any] | None = None
        last_oom: RuntimeError | None = None

        for attempt in attempts:
            model = YOLO(str(attempt["model_source"]))
            try:
                results = model.train(
                    data=str(self.dataset_yaml_path),
                    epochs=training_epochs,
                    batch=int(attempt["batch"]),
                    imgsz=int(attempt["imgsz"]),
                    device=training_device,
                    project=str(project_dir),
                    name=project_name,
                    patience=training_patience,
                    workers=training_workers,
                    cache=training_cache,
                    amp=training_amp,
                    optimizer=training_optimizer,
                    lr0=training_lr0,
                    weight_decay=training_weight_decay,
                    exist_ok=True,
                    verbose=False,
                    plots=False,
                    resume=bool(resume),
                )
                attempt_used = attempt
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                last_oom = exc
                continue

        if results is None:
            if last_oom is not None:
                raise RuntimeError("Training failed after all OOM fallback attempts") from last_oom
            raise RuntimeError("Training did not produce results")

        best_weight = None
        for candidate in [
            project_dir / project_name / "weights" / "best.pt",
            project_dir / project_name / "weights" / "last.pt",
        ]:
            if candidate.exists():
                best_weight = candidate
                break

        return {
            "data_yaml": str(self.dataset_yaml_path),
            "project_dir": str(project_dir),
            "best_weight": str(best_weight) if best_weight else None,
            "train_results": str(results),
            "attempt_used": attempt_used or {},
            "taco_exported_images": int(export_state.get("exported_images", 0)),
            "taco_exported_labels": int(export_state.get("exported_labels", 0)),
        }

    def _build_train_attempts(
        self, model_sources: list[str], batch: int, imgsz: int, allow_oom_fallback: bool
    ) -> list[dict[str, Any]]:
        attempts: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int]] = set()
        for model_source in model_sources:
            candidates = [(batch, imgsz)]
            if allow_oom_fallback:
                if batch > 1:
                    candidates.append((1, imgsz))
                for fallback_imgsz in (1024, 768, 640):
                    if imgsz > fallback_imgsz:
                        candidates.append((1, fallback_imgsz))
            for cb, ci in candidates:
                key = (model_source, int(cb), int(ci))
                if key in seen:
                    continue
                seen.add(key)
                attempts.append({"model_source": model_source, "batch": int(cb), "imgsz": int(ci)})
        return attempts

    # ------------------------------------------------------------------
    # TACO export
    # ------------------------------------------------------------------

    def _ensure_taco_yolo_export(self) -> dict[str, Any]:
        if self._taco_export_state is None:
            self._taco_export_state = self._build_taco_export_state(dry_run=False)
        return self._taco_export_state

    def _resolve_taco_annotations_path(self) -> Path:
        names = YOLO26_SEG_CONFIG.get("dataset_annotations_names", ["annotations.json"])
        if isinstance(names, str):
            names = [names]
        preferred: Path | None = None
        for name in names:
            candidate = self.dataset_root / "data" / str(name)
            if preferred is None:
                preferred = candidate
            if candidate.exists():
                return candidate
        return preferred or (self.dataset_root / "data" / "annotations.json")

    def _build_taco_export_state(self, dry_run: bool) -> dict[str, Any]:
        state: dict[str, Any] = {
            "source_images": 0,
            "exported_images": 0,
            "exported_labels": 0,
            "missing_images": 0,
            "invalid_polygons": 0,
            "splits": {"train": 0, "val": 0, "test": 0},
        }
        self.dataset_annotations_path = self._resolve_taco_annotations_path()
        if not self.dataset_annotations_path.exists():
            return state
        try:
            payload = json.loads(self.dataset_annotations_path.read_text(encoding="utf-8"))
        except Exception:
            return state

        images = payload.get("images", []) or []
        annotations = payload.get("annotations", []) or []
        annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in annotations:
            image_id = annotation.get("image_id")
            if image_id is None:
                continue
            annotations_by_image[int(image_id)].append(annotation)

        state["source_images"] = len(images)
        if dry_run:
            return state

        self.dataset_export_root.mkdir(parents=True, exist_ok=True)
        images_root = self.dataset_export_root / "images"
        labels_root = self.dataset_export_root / "labels"
        for split in ("train", "val", "test"):
            (images_root / split).mkdir(parents=True, exist_ok=True)
            (labels_root / split).mkdir(parents=True, exist_ok=True)

        for image_info in images:
            relative_image = Path(str(image_info.get("file_name", "")))
            if not relative_image.parts:
                continue
            image_id = int(image_info.get("id", -1))
            width = int(image_info.get("width", 0))
            height = int(image_info.get("height", 0))
            source_image = self.dataset_root / "data" / relative_image
            if not source_image.exists():
                state["missing_images"] += 1
                continue
            split_name = self._resolve_taco_split(relative_image.as_posix(), image_id)
            target_image = images_root / split_name / relative_image
            target_label = labels_root / split_name / relative_image.with_suffix(".txt")
            target_image.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            self._link_or_copy_file(source_image, target_image)
            label_lines = self._build_taco_label_lines(
                annotations_by_image.get(image_id, []), width, height, state
            )
            target_label.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
            )
            state["exported_images"] += 1
            state["exported_labels"] += 1
            state["splits"][split_name] += 1

        self.dataset_yaml_path.write_text(self._build_taco_data_yaml_text(), encoding="utf-8")
        (self.dataset_export_root / "metadata.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return state

    def _build_taco_data_yaml_text(self) -> str:
        return (
            f"path: {self.dataset_export_root.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "nc: 1\n"
            "names:\n"
            f"  0: {self.dataset_single_class_name}\n"
        )

    def _resolve_taco_split(self, relative_image_path: str, image_id: int) -> str:
        hash_value = int.from_bytes(
            hashlib.md5(f"{image_id}:{relative_image_path}".encode("utf-8")).digest(), "big"
        )
        ratio = (hash_value % 1000) / 1000.0
        train_cutoff = float(YOLO26_SEG_CONFIG["split_train_ratio"])
        val_cutoff = train_cutoff + float(YOLO26_SEG_CONFIG["split_val_ratio"])
        if ratio < train_cutoff:
            return "train"
        if ratio < val_cutoff:
            return "val"
        return "test"

    def _link_or_copy_file(self, source: Path, target: Path) -> None:
        if target.exists():
            return
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)

    def _build_taco_label_lines(
        self,
        annotations: list[dict[str, Any]],
        width: int,
        height: int,
        state: dict[str, Any],
    ) -> list[str]:
        label_lines: list[str] = []
        for annotation in annotations:
            if int(annotation.get("iscrowd", 0)):
                continue
            segments = annotation.get("segmentation", [])
            if not isinstance(segments, list):
                state["invalid_polygons"] += 1
                continue
            for polygon in segments:
                if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                    state["invalid_polygons"] += 1
                    continue
                pts: list[str] = []
                for i in range(0, len(polygon), 2):
                    x = min(max(float(polygon[i]) / max(width, 1), 0.0), 1.0)
                    y = min(max(float(polygon[i + 1]) / max(height, 1), 0.0), 1.0)
                    pts.extend([f"{x:.6f}", f"{y:.6f}"])
                label_lines.append("0 " + " ".join(pts))
        return label_lines
