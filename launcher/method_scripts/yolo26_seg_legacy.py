from __future__ import annotations

import hashlib
import json
import logging
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
	from ..utils.io_utils import sanitize_folder_component, write_image
	from ..utils.viz_utils import annotate_panel, blend_with_alpha, pad_to_size, resize_if_too_large
except ImportError:
	from utils.io_utils import sanitize_folder_component, write_image
	from utils.viz_utils import annotate_panel, blend_with_alpha, pad_to_size, resize_if_too_large

try:
    import torch
except ImportError:
    torch = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

YOLO26_SEG_CONFIG = {
	# ----------------------------
	# Model checkpoints
	# ----------------------------
	# Базовая pretrained-модель, с которой стартует inference/training (если нет локальных weights_path).
	"model_name": "yolo26m-seg.pt",
	# Локальный fine-tuned чекпоинт, который должен использоваться по умолчанию.
	# Fine-tuned на custom dataset (после TACO). TACO-веса: weights/yolo26m_seg_taco_best.pt
	"weights_path": Path(__file__).resolve().parent.parent.parent / "weights" / "p2_c6_s1_best.pt",

	# ----------------------------
	# TACO dataset export
	# ----------------------------
	# Корень TACO датасета (с JSON аннотациями и картинками).
	"dataset_root": Path(__file__).resolve().parent.parent.parent / "datasets" / "TACO",
	# Папка внутри dataset_root, где сохраняется экспорт в YOLO-формат.
	"dataset_export_subdir": "yolo_seg",
	# Имена JSON-файлов, из которых можно собрать export (выберется первый существующий).
	"dataset_annotations_names": ["annotations.json", "annotations_unofficial.json"],
	# Имя единственного класса в YOLO dataset.yaml (одна категория: trash).
	"dataset_single_class_name": "trash",
	# Если True, runner автоматически строит YOLO export из TACO перед inference/training.
	"prepare_taco_export": True,

	# ----------------------------
	# Dataset split ratios (TACO export)
	# ----------------------------
	# Доля изображений, отправляемых в train split при экспорте.
	"split_train_ratio": 0.8,
	# Доля изображений, отправляемых в val split при экспорте.
	"split_val_ratio": 0.1,

	# ----------------------------
	# Inference thresholds & output limits
	# ----------------------------
	# Порог confidence для крупных объектов (площадь >= large_object_area_px).
	"confidence_threshold": 0.12,
	# Нижний порог для model.predict — собираем кандидатов, фильтруем в postprocess.
	"predict_confidence_floor": 0.04,
	# Микро-объекты (мелкий окурок ~55–280 px на ref=1024; на 4K ≈850–4300 px).
	"micro_object_area_px": 280,
	"micro_object_confidence_threshold": 0.05,
	# Мелкий мусор / окурки (~280–850 px).
	"tiny_object_area_px": 280,
	"tiny_object_confidence_threshold": 0.28,
	# Средний размер — камни на гравии (~850–3200 px), высокий conf.
	"medium_object_area_px": 850,
	"medium_object_confidence_threshold": 0.42,
	# Камни на гравии (~1–3k px) попадают сюда — высокий conf отсекает ложняк.
	"small_object_area_px": 3200,
	"small_object_confidence_threshold": 0.40,
	# Настоящий крупный мусор (упаковка, пакет): area >= large_object_area_px.
	"large_object_area_px": 3200,
	# Доля кадра: выше порога — жёстче conf (гравийное поле на pair 1 и т.п.).
	"huge_object_mask_image_fraction": 0.15,
	"huge_object_confidence_threshold": 0.55,
	"oversized_object_mask_image_fraction": 0.20,
	"oversized_object_confidence_threshold": 0.70,
	# IoU для NMS внутри YOLO: низкое значение (0.01) оставляет дубликаты и дробит объекты.
	"iou_threshold": 0.45,
	# Match training imgsz (we trained with imgsz=1280).
	# Размер входа для обычного (не тайлового) inferencе.
	"image_size": 1280,
	# Максимум детекций на изображение (защита от runaway).
	"max_det": 200,
	# Retina masks — маски в разрешении исходного кадра, чётче контуры.
	"retina_masks": True,
	# Доп. проход с низким conf для поиска окурков и мелкого мусора.
	"small_object_recall_pass": True,
	"small_recall_confidence_floor": 0.07,
	"small_recall_max_area_px": 6500,
	# Пороги площади (micro/medium/…) заданы для кадра с max(side)≈1024; масштабируются для 4K.
	"area_threshold_reference_side": 1024,
	# Retina masks только если кадр не слишком большой (иначе OOM на 8GB GPU).
	"retina_masks_max_image_side": 2048,
	# Малые превью (bonus/, thumbnails): апскейл до min side перед inferencе, маски возвращаются в исходный размер.
	"small_image_upscale": True,
	"min_inference_image_side": 2880,

	# ----------------------------
	# Runtime settings
	# ----------------------------
	# Устройство для inference: "auto" -> cuda если есть, иначе cpu.
	"device": "auto",
	# Если True, принудительно используем CPU даже при наличии CUDA.
	"force_cpu": False,
	# Фильтр по классам: None -> все классы, иначе разрешенные class id/names.
	"class_filter": None,

	# ----------------------------
	# Tiling inference & tile-level merging
	# ----------------------------
	# auto — тайлы 1280px на 4K-кадрах (окурки не сжимаются в 30px); off только для превью ≤2K.
	"tile_inference_mode": "auto",  # off, auto, always
	# В auto-режиме тайлинг запускается, когда max(height,width) >= tile_min_image_side.
	"tile_min_image_side": 1600,
	# Размер (в пикселях) одного тайла для sliding-window (если тайлинг включён).
	"tile_size": 1280,
	# Перекрытие между тайлами как доля tile_size.
	"tile_overlap_ratio": 0.45,
	# Also match training imgsz to avoid extra downscaling inside tiles.
	# Размер, который запрашиваем у модели внутри каждого тайла.
	"tile_predict_image_size": 1280,
	# Лимит числа тайлов на кадр, чтобы не упереться в бесконечные раскладки.
	"tile_max_tiles": 500,
	# IoU-порог для объединения (NMS) детекций между тайлами.
	"tile_nms_iou": 0.55,
	# Фильтр по минимальной площади маски (в пикселях) на уровне тайла.
	"tile_min_mask_area_px": 55,

	# ----------------------------
	# Default training hyperparameters (used by TACO training)
	# ----------------------------
	# Кол-во эпох по умолчанию для train_on_taco().
	"train_epochs": 90,
	# Batch size по умолчанию для train_on_taco() (для памяти обычно делаем небольшой).
	"train_batch": 2,
	# imgsz по умолчанию для train_on_taco() (используется как baseline при отсутствии override).
	"train_image_size": 768,
	# Early stopping patience для train_on_taco().
	"train_patience": 20,
	# Число workers для даталоадера в train_on_taco().
	"train_workers": 2,
	# Режим кэша для Ultralytics training (например "disk").
	"train_cache": "False",
	# Включение AMP (ускоряет и снижает VRAM).
	"train_amp": True,
	# Оптимизатор в режиме Ultralytics: "auto" -> выбрать автоматически.
	"train_optimizer": "auto",
	# Стартовый learning rate (lr0) для train_on_taco().
	"train_lr0": 0.01,
	# Weight decay для train_on_taco().
	"train_weight_decay": 0.0005,
	# Список fallback моделей, если основная модель упирается в OOM во время обучения.
	"train_model_fallbacks": ["yolo26s-seg.pt"],

	# ----------------------------
	# Visualization & summarization
	# ----------------------------
	# Прозрачность маски при наложении на изображение в preview/overlay.
	"mask_alpha": 0.95,
	# Максимальная ширина preview-коллажа (после масштабирования).
	"preview_max_width": 4000,
	# Максимальная высота preview-коллажа (после масштабирования).
	"preview_max_height": 3000,
	# Высота полосы заголовка на панели превью.
	"panel_title_height": 44,
	# Минимальная площадь маски (в пикселях) — отсекает мелкие ложные срабатывания.
	"min_mask_area_px": 55,
	# Порог вероятности маски: выше = плотнее контур (меньше «выплывания»).
	"mask_probability_threshold": 0.62,
	"mask_probability_threshold_small": 0.48,
	# Подтягивание контуров: обрезка по bbox и лёгкая эрозия крупных масок.
	"mask_refinement": True,
	"mask_clip_to_box": True,
	"mask_box_inset_px": 3,
	"mask_erode_px": 1,
	"mask_erode_medium_area_px": 500,
	"mask_erode_medium_px": 2,
	"mask_erode_large_area_px": 1200,
	"mask_erode_large_px": 4,
	# Склеивать фрагменты одного объекта (трубочка, упаковка) после инференса.
	"merge_fragment_masks": True,
	# Порог mask-IoU для слияния фрагментов.
	"merge_mask_iou_threshold": 0.15,
	# Макс. зазор между bbox (px) для слияния соседних фрагментов одного класса.
	"merge_box_gap_px": 28,
	# Не склеивать маски, если объединение займёт больше доли кадра (ложное «гравийное поле»).
	"merge_max_combined_mask_image_fraction": 0.12,
	"merge_large_mask_image_fraction": 0.08,
	"merge_large_mask_min_iou": 0.40,
	# Отсекать ложные «квадраты» на стене/полу: крупный bbox + высокая заполненность маски.
	"reject_background_blobs": True,
	"reject_blob_min_bbox_image_fraction": 0.010,
	"reject_blob_min_mask_image_fraction": 0.015,
	"reject_blob_min_mask_fill_ratio": 0.68,
	"reject_blob_keep_confidence": 0.40,
	# Классический «квадрат на стене» — только если маска >= 10% кадра (не резать компактный мусор ~8%).
	"reject_blob_classic_min_mask_image_fraction": 0.10,
	# Крупная маска с низким conf (стена/пол после гомографии, fill может быть <0.68 из-за тайлов).
	"reject_blob_large_mask_image_fraction": 0.025,
	"reject_blob_large_mask_max_confidence": 0.35,
	"reject_blob_large_mask_min_fill_ratio": 0.50,
	# Камешки на гравии (верхний левый сектор before): компактные маски с низким conf.
	"reject_gravel_pebbles": True,
	"reject_gravel_max_cx_fraction": 0.17,
	"reject_gravel_max_cy_fraction": 0.30,
	"reject_gravel_max_area_px": 10000,
	"reject_gravel_min_fill_ratio": 0.58,
	"reject_gravel_max_confidence": 0.34,
	# Камешки по всему кадру (after и разбросанный гравий): круглые маски с низким conf.
	"reject_compact_pebbles": True,
	"reject_compact_pebble_max_area_px": 10000,
	"reject_compact_pebble_min_fill_ratio": 0.60,
	"reject_compact_pebble_max_confidence": 0.25,
	# Микро-шум recall-прохода (крошечные ложняки с conf < 0.12).
	"reject_low_conf_specks": True,
	"reject_speck_max_area_px": 6000,
	"reject_speck_max_confidence": 0.12,
	# Цветовая карта для heatmap при построении difference preview.
	"colormap": cv2.COLORMAP_TURBO,
}


class _SimpleBoxes:
	def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
		self.xyxy = xyxy
		self.conf = conf
		self.cls = cls


class _SimpleMasks:
	def __init__(self, data: np.ndarray):
		self.data = data


class _SimpleResult:
	def __init__(self, boxes: _SimpleBoxes, masks: _SimpleMasks):
		self.boxes = boxes
		self.masks = masks

try:
	from ..core import AnalysisResult
	from ..methods import get_method_spec
except ImportError:
	from core import AnalysisResult
	from methods import get_method_spec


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
		self._model = None
		self._model_source = None
		self._taco_export_state: dict[str, Any] | None = None

	@property
	def label(self) -> str:
		return self.spec.label

	def analyze(self, before_path: str | Path, after_path: str | Path) -> AnalysisResult:
		if YOLO is None:
			raise RuntimeError("ultralytics is not installed in the active environment")

		taco_state = self._ensure_taco_yolo_export() if self.prepare_taco_export else self._build_taco_export_state(dry_run=True)

		before = Path(before_path)
		after = Path(after_path)
		before_img = self._read_color_image(before)
		after_img = self._read_color_image(after)

		model = self._load_model()
		device_used = self._resolve_device()
		class_ids = self._resolve_class_ids(model)

		before_result, before_ms, before_tile_count = self._predict(model, before_img, device_used, class_ids)
		after_result, after_ms, after_tile_count = self._predict(model, after_img, device_used, class_ids)
		_, before_upscale = self._maybe_upscale_for_inference(before_img)
		_, after_upscale = self._maybe_upscale_for_inference(after_img)

		before_summary = self._summarize_prediction(before_img, before_result, before_ms, side="before")
		after_summary = self._summarize_prediction(after_img, after_result, after_ms, side="after")
		has_any_detections = bool(before_summary["instance_count"] or after_summary["instance_count"])
		diff_preview = self._build_diff_preview(before_img, after_img)

		preview = self._compose_preview(
			before_img=before_img,
			after_img=after_img,
			before_overlay=before_summary["overlay"],
			after_overlay=after_summary["overlay"],
			diff_preview=diff_preview,
			has_any_detections=has_any_detections,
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
			"image_size": int(YOLO26_SEG_CONFIG["image_size"]),
			"confidence_threshold": float(YOLO26_SEG_CONFIG["confidence_threshold"]),
			"iou_threshold": float(YOLO26_SEG_CONFIG["iou_threshold"]),
			"tile_inference_mode": str(YOLO26_SEG_CONFIG["tile_inference_mode"]),
			"tile_size": int(YOLO26_SEG_CONFIG["tile_size"]),
			"tile_overlap_ratio": float(YOLO26_SEG_CONFIG["tile_overlap_ratio"]),
			"before_tile_count": int(before_tile_count),
			"after_tile_count": int(after_tile_count),
			"min_inference_image_side": int(YOLO26_SEG_CONFIG.get("min_inference_image_side", 2880)),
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

		summary = "YOLO26 segmentation inference on a before/after pair with device fallback and mask aggregation."
		model_source_str = metrics.get("model_source", "unknown")
		model_source_name = Path(model_source_str).name if model_source_str else "unknown"
		preview_text = (
			f"Model weights: {model_source_name} ({model_source_str})\n"
			f"Device: {device_used} (requested: {self.device})\n"
			f"TACO export: {self.dataset_yaml_path if self.dataset_yaml_path.exists() else 'not prepared'}\n"
			f"Tile inference mode: {metrics['tile_inference_mode']} (before tiles: {before_tile_count}, after tiles: {after_tile_count})\n"
			f"Before instances: {metrics['before_instance_count']}, mask area: {before_mask_area}px\n"
			f"After instances: {metrics['after_instance_count']}, mask area: {after_mask_area}px\n"
			f"Mask area delta ratio: {metrics['mask_area_delta_ratio']:.6f}\n"
			f"Empty detection fallback: {'diff preview' if not has_any_detections else 'not used'}"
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

	def _load_model(self):
		model_source = self._resolve_model_source()
		if self._model is None or self._model_source != model_source:
			logger.info(f"Yolo26SegRunner: Loading model weights: {model_source}")
			self._model = YOLO(str(model_source))
			self._model_source = model_source
		return self._model

	def _resolve_model_source(self) -> Path | str:
		if self.weights_path is not None and self.weights_path.exists():
			logger.info(f"Yolo26SegRunner: Using weights_path: {self.weights_path}")
			return self.weights_path

		candidate_weights = [
			Path(__file__).resolve().parent.parent.parent / "datasets" / "custom" / "masks_for_training_yolo" / "runs" / "yolo26m_seg_dataset" / "weights" / "best.pt",
			Path(__file__).resolve().parent.parent.parent / "datasets" / "custom" / "masks_for_training_yolo" / "runs" / "yolo26m_seg_custom" / "weights" / "best.pt",
			self.dataset_export_root / "weights" / "best.pt",
			self.dataset_export_root / "weights" / "last.pt",
			self.dataset_export_root / "runs" / "train" / "weights" / "best.pt",
			self.dataset_export_root / "runs" / "train" / "weights" / "last.pt",
		]
		repo_run_root = self.dataset_root.parent.parent / "runs" / "segment" / "datasets" / "TACO" / "yolo_seg" / "runs"
		run_roots = [repo_run_root, self.dataset_export_root / "runs"]
		for runs_root in run_roots:
			if runs_root.exists():
				run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
				run_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
				for run_dir in run_dirs:
					candidate_weights.append(run_dir / "weights" / "best.pt")
					candidate_weights.append(run_dir / "weights" / "last.pt")
		for candidate in candidate_weights:
			if candidate.exists():
				logger.info(f"Yolo26SegRunner: Found candidate weights: {candidate}")
				return candidate

		logger.info(f"Yolo26SegRunner: No candidate weights found, using fallback model_name: {self.model_name}")
		return self.model_name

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

		training_device = device or self._resolve_device()
		training_epochs = int(epochs or YOLO26_SEG_CONFIG["train_epochs"])
		training_batch = max(1, int(batch or YOLO26_SEG_CONFIG["train_batch"]))
		training_imgsz = max(320, int(imgsz or YOLO26_SEG_CONFIG["train_image_size"]))
		training_patience = int(patience or YOLO26_SEG_CONFIG["train_patience"])
		training_workers = max(0, int(YOLO26_SEG_CONFIG["train_workers"] if workers is None else workers))
		training_cache = YOLO26_SEG_CONFIG["train_cache"] if cache is None else cache
		training_amp = bool(YOLO26_SEG_CONFIG["train_amp"] if amp is None else amp)
		training_optimizer = str(optimizer or YOLO26_SEG_CONFIG["train_optimizer"])
		training_lr0 = float(lr0 if lr0 is not None else YOLO26_SEG_CONFIG["train_lr0"])
		training_weight_decay = float(weight_decay if weight_decay is not None else YOLO26_SEG_CONFIG["train_weight_decay"])
		project_dir = self.dataset_export_root / "runs"
		project_dir.mkdir(parents=True, exist_ok=True)

		model_sources: list[str] = []
		if initial_weights is not None:
			model_sources.append(str(initial_weights))
		elif from_pretrained:
			model_sources.append(str(self.model_name))
			if allow_oom_fallback:
				for fallback_model in YOLO26_SEG_CONFIG.get("train_model_fallbacks", []):
					candidate = str(fallback_model)
					if candidate and candidate not in model_sources:
						model_sources.append(candidate)
		elif self.weights_path is not None and self.weights_path.exists():
			model_sources.append(str(self.weights_path))
		else:
			resolved_source = self._resolve_model_source()
			if isinstance(resolved_source, Path) and resolved_source.exists():
				model_sources.append(str(resolved_source))
			else:
				model_sources.append(str(self.model_name))
			if allow_oom_fallback:
				for fallback_model in YOLO26_SEG_CONFIG.get("train_model_fallbacks", []):
					candidate = str(fallback_model)
					if candidate and candidate not in model_sources:
						model_sources.append(candidate)

		attempts = self._build_train_attempts(model_sources, training_batch, training_imgsz, allow_oom_fallback)
		results = None
		attempt_used: dict[str, Any] | None = None
		last_oom_error: RuntimeError | None = None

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
				last_oom_error = exc
				continue

		if results is None:
			if last_oom_error is not None:
				raise RuntimeError("Training failed after all OOM fallback attempts") from last_oom_error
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
		self,
		model_sources: list[str],
		batch: int,
		imgsz: int,
		allow_oom_fallback: bool,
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

			for candidate_batch, candidate_imgsz in candidates:
				key = (model_source, int(candidate_batch), int(candidate_imgsz))
				if key in seen:
					continue
				seen.add(key)
				attempts.append(
					{
						"model_source": model_source,
						"batch": int(candidate_batch),
						"imgsz": int(candidate_imgsz),
					}
				)

		return attempts

	def _ensure_taco_yolo_export(self) -> dict[str, Any]:
		if self._taco_export_state is None:
			self._taco_export_state = self._build_taco_export_state(dry_run=False)
		return self._taco_export_state

	def _resolve_taco_annotations_path(self) -> Path:
		annotations_names = YOLO26_SEG_CONFIG.get("dataset_annotations_names", ["annotations.json"])
		if isinstance(annotations_names, str):
			annotations_names = [annotations_names]

		preferred_path: Path | None = None
		for annotation_name in annotations_names:
			candidate = self.dataset_root / "data" / str(annotation_name)
			if preferred_path is None:
				preferred_path = candidate
			if candidate.exists():
				return candidate

		return preferred_path or (self.dataset_root / "data" / "annotations.json")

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
			label_lines = self._build_taco_label_lines(annotations_by_image.get(image_id, []), width, height, state)
			target_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
			state["exported_images"] += 1
			state["exported_labels"] += 1
			state["splits"][split_name] += 1

		self.dataset_yaml_path.write_text(self._build_taco_data_yaml_text(), encoding="utf-8")
		(self.dataset_export_root / "metadata.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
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
		split_seed = f"{image_id}:{relative_image_path}"
		hash_value = int.from_bytes(hashlib.md5(split_seed.encode("utf-8")).digest(), "big")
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
				normalized_points: list[str] = []
				for index in range(0, len(polygon), 2):
					x = float(polygon[index]) / max(width, 1)
					y = float(polygon[index + 1]) / max(height, 1)
					x = min(max(x, 0.0), 1.0)
					y = min(max(y, 0.0), 1.0)
					normalized_points.append(f"{x:.6f}")
					normalized_points.append(f"{y:.6f}")
				label_lines.append("0 " + " ".join(normalized_points))
		return label_lines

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

	def _predict(self, model, image: np.ndarray, device: str, class_ids: list[int] | None) -> tuple[Any, float, int]:
		original_shape = image.shape[:2]
		inference_image, upscale_scale = self._maybe_upscale_for_inference(image)
		start = perf_counter()
		tile_count = 1
		if self._should_use_tile_inference(inference_image):
			result, tile_count = self._predict_tiled(model, inference_image, device, class_ids)
		else:
			results = self._run_model_predict(
				model,
				inference_image,
				device,
				class_ids,
				imgsz=int(YOLO26_SEG_CONFIG["image_size"]),
			)
			if not results:
				raise RuntimeError("YOLO prediction returned no results")
			result = results[0]

		elapsed_ms = (perf_counter() - start) * 1000.0
		result = self._postprocess_result(result, inference_image.shape[:2])
		if YOLO26_SEG_CONFIG.get("small_object_recall_pass", True):
			if tile_count > 1 or self._should_use_tile_inference(inference_image):
				result = self._append_tiled_small_recall(model, inference_image, device, class_ids, result)
			else:
				result = self._append_small_object_recall(model, inference_image, device, class_ids, result)
		if upscale_scale != 1.0:
			result = self._remap_result_to_shape(result, upscale_scale, original_shape)
		return result, elapsed_ms, tile_count

	def _maybe_upscale_for_inference(self, image: np.ndarray) -> tuple[np.ndarray, float]:
		if not bool(YOLO26_SEG_CONFIG.get("small_image_upscale", True)):
			return image, 1.0

		min_side = max(512, int(YOLO26_SEG_CONFIG.get("min_inference_image_side", 2560)))
		height, width = image.shape[:2]
		max_side = max(height, width)
		if max_side >= min_side:
			return image, 1.0

		scale = min_side / float(max_side)
		new_width = max(1, int(round(width * scale)))
		new_height = max(1, int(round(height * scale)))
		upscaled = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
		return upscaled, scale

	def _remap_result_to_shape(
		self,
		result: _SimpleResult,
		scale: float,
		target_shape: tuple[int, int],
	) -> _SimpleResult:
		if scale == 1.0:
			return result

		target_height, target_width = target_shape
		boxes = result.boxes.xyxy
		confidences = result.boxes.conf
		class_ids = result.boxes.cls
		if hasattr(boxes, "detach"):
			boxes = boxes.detach().cpu().numpy()
			confidences = confidences.detach().cpu().numpy()
			class_ids = class_ids.detach().cpu().numpy()
		else:
			boxes = np.asarray(boxes, dtype=np.float32)
			confidences = np.asarray(confidences, dtype=np.float32)
			class_ids = np.asarray(class_ids, dtype=np.float32)

		boxes = boxes.astype(np.float32, copy=False) / float(scale)
		mask_data = result.masks.data
		if hasattr(mask_data, "detach"):
			mask_data = mask_data.detach().cpu().numpy()
		else:
			mask_data = np.asarray(mask_data)

		if mask_data.ndim == 2:
			mask_data = mask_data[None, ...]

		remapped_masks: list[np.ndarray] = []
		for mask in mask_data:
			mask_bool = mask.astype(bool) if mask.dtype == bool else (mask > 0.5)
			if mask_bool.shape != (target_height, target_width):
				mask_bool = cv2.resize(
					mask_bool.astype(np.uint8),
					(target_width, target_height),
					interpolation=cv2.INTER_NEAREST,
				).astype(bool)
			remapped_masks.append(mask_bool)

		if remapped_masks:
			mask_stack = np.stack(remapped_masks, axis=0)
		else:
			mask_stack = np.zeros((0, target_height, target_width), dtype=bool)

		return _SimpleResult(
			_SimpleBoxes(boxes.astype(np.float32), confidences.astype(np.float32), class_ids.astype(np.float32)),
			_SimpleMasks(mask_stack),
		)

	def _run_model_predict(
		self,
		model,
		image: np.ndarray,
		device: str,
		class_ids: list[int] | None,
		imgsz: int,
		confidence: float | None = None,
	) -> list[Any]:
		if confidence is None:
			confidence = float(YOLO26_SEG_CONFIG.get("predict_confidence_floor", YOLO26_SEG_CONFIG["confidence_threshold"]))
		use_retina = self._should_use_retina_masks(image)
		return model.predict(
			source=image,
			device=device,
			imgsz=int(imgsz),
			conf=float(confidence),
			iou=float(YOLO26_SEG_CONFIG["iou_threshold"]),
			max_det=int(YOLO26_SEG_CONFIG["max_det"]),
			classes=class_ids,
			retina_masks=use_retina,
			verbose=False,
		)

	def _should_use_retina_masks(self, image: np.ndarray) -> bool:
		if not bool(YOLO26_SEG_CONFIG.get("retina_masks", True)):
			return False
		limit = max(512, int(YOLO26_SEG_CONFIG.get("retina_masks_max_image_side", 2048)))
		return max(image.shape[:2]) <= limit

	def _area_scale_factor(self, image_shape: tuple[int, ...]) -> float:
		reference_side = max(1.0, float(YOLO26_SEG_CONFIG.get("area_threshold_reference_side", 1024)))
		max_side = max(float(image_shape[0]), float(image_shape[1]))
		return (max_side / reference_side) ** 2

	def _scaled_area_px(self, config_key: str, image_shape: tuple[int, ...], fallback: int = 0) -> int:
		base = int(YOLO26_SEG_CONFIG.get(config_key, fallback))
		return max(1, int(round(base * self._area_scale_factor(image_shape))))

	def _should_use_tile_inference(self, image: np.ndarray) -> bool:
		mode = str(YOLO26_SEG_CONFIG.get("tile_inference_mode", "auto")).strip().lower()
		if mode in {"off", "false", "0"}:
			return False
		if mode in {"always", "on", "true", "1"}:
			return True
		min_side = int(YOLO26_SEG_CONFIG.get("tile_min_image_side", 1400))
		return max(image.shape[:2]) >= max(1, min_side)

	def _predict_tiled(
		self,
		model,
		image: np.ndarray,
		device: str,
		class_ids: list[int] | None,
		confidence: float | None = None,
		max_instance_area: int | None = None,
	) -> tuple[Any, int]:
		height, width = image.shape[:2]
		tile_size = max(128, int(YOLO26_SEG_CONFIG.get("tile_size", 768)))
		overlap_ratio = float(YOLO26_SEG_CONFIG.get("tile_overlap_ratio", 0.2))
		overlap_px = max(0, int(tile_size * overlap_ratio))
		stride = max(32, tile_size - overlap_px)
		tile_predict_size = max(128, int(YOLO26_SEG_CONFIG.get("tile_predict_image_size", tile_size)))
		max_tiles = max(1, int(YOLO26_SEG_CONFIG.get("tile_max_tiles", 144)))
		min_mask_area = max(0, int(YOLO26_SEG_CONFIG.get("tile_min_mask_area_px", YOLO26_SEG_CONFIG["min_mask_area_px"])))

		y_starts = self._build_tile_starts(height, tile_size, stride)
		x_starts = self._build_tile_starts(width, tile_size, stride)

		all_boxes: list[np.ndarray] = []
		all_confidences: list[float] = []
		all_class_ids: list[float] = []
		all_masks: list[np.ndarray] = []
		tile_counter = 0

		for y0 in y_starts:
			for x0 in x_starts:
				tile_counter += 1
				if tile_counter > max_tiles:
					raise RuntimeError(f"Tile inference aborted: tile limit exceeded ({max_tiles})")

				y1 = min(height, y0 + tile_size)
				x1 = min(width, x0 + tile_size)
				tile_image = image[y0:y1, x0:x1]
				if tile_image.size == 0:
					continue

				tile_results = self._run_model_predict(
					model,
					tile_image,
					device,
					class_ids,
					imgsz=min(tile_predict_size, max(tile_image.shape[:2])),
					confidence=confidence,
				)
				if not tile_results:
					continue

				tile_result = tile_results[0]
				tile_boxes, tile_confidences, tile_class_ids = self._extract_boxes_data(tile_result)
				tile_masks = self._extract_mask_array(getattr(tile_result, "masks", None), tile_image.shape[:2])

				if tile_boxes.shape[0] == 0 or tile_masks.shape[0] == 0:
					continue

				instance_count = min(tile_boxes.shape[0], tile_masks.shape[0])
				for index in range(instance_count):
					mask = tile_masks[index]
					mask_area = int(np.count_nonzero(mask))
					if mask_area < min_mask_area:
						continue
					if max_instance_area is not None and mask_area > max_instance_area:
						continue

					box = tile_boxes[index].astype(np.float32, copy=True)
					box[0] += float(x0)
					box[2] += float(x0)
					box[1] += float(y0)
					box[3] += float(y0)
					box[0] = float(np.clip(box[0], 0, width - 1))
					box[2] = float(np.clip(box[2], 0, width - 1))
					box[1] = float(np.clip(box[1], 0, height - 1))
					box[3] = float(np.clip(box[3], 0, height - 1))

					full_mask = np.zeros((height, width), dtype=bool)
					full_mask[y0:y1, x0:x1] = mask[: y1 - y0, : x1 - x0]

					all_boxes.append(box)
					all_confidences.append(float(tile_confidences[index]))
					all_class_ids.append(float(tile_class_ids[index]))
					all_masks.append(full_mask)

		if not all_boxes:
			empty_boxes = np.empty((0, 4), dtype=np.float32)
			empty_scores = np.empty((0,), dtype=np.float32)
			empty_classes = np.empty((0,), dtype=np.float32)
			empty_masks = np.zeros((0, height, width), dtype=bool)
			return _SimpleResult(_SimpleBoxes(empty_boxes, empty_scores, empty_classes), _SimpleMasks(empty_masks)), tile_counter

		boxes = np.vstack(all_boxes).astype(np.float32)
		confidences = np.asarray(all_confidences, dtype=np.float32)
		class_ids_array = np.asarray(all_class_ids, dtype=np.float32)
		masks = np.stack(all_masks).astype(bool)

		keep = self._nms_indices(boxes, confidences, float(YOLO26_SEG_CONFIG.get("tile_nms_iou", 0.5)))
		if keep.size:
			boxes = boxes[keep]
			confidences = confidences[keep]
			class_ids_array = class_ids_array[keep]
			masks = masks[keep]

		max_det = max(1, int(YOLO26_SEG_CONFIG["max_det"]))
		if boxes.shape[0] > max_det:
			order = np.argsort(confidences)[::-1][:max_det]
			boxes = boxes[order]
			confidences = confidences[order]
			class_ids_array = class_ids_array[order]
			masks = masks[order]

		return _SimpleResult(_SimpleBoxes(boxes, confidences, class_ids_array), _SimpleMasks(masks)), tile_counter

	def _build_tile_starts(self, size: int, tile_size: int, stride: int) -> list[int]:
		if size <= tile_size:
			return [0]

		starts = list(range(0, max(1, size - tile_size + 1), max(1, stride)))
		last = max(0, size - tile_size)
		if not starts or starts[-1] != last:
			starts.append(last)
		return starts

	def _extract_boxes_data(self, result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		boxes = getattr(result, "boxes", None)
		if boxes is None:
			return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

		box_array = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
		confidences = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
		class_ids = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)
		return box_array.astype(np.float32), confidences.astype(np.float32), class_ids.astype(np.float32)

	def _nms_indices(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
		if boxes.size == 0:
			return np.empty((0,), dtype=np.int32)

		order = np.argsort(scores)[::-1]
		keep: list[int] = []

		while order.size > 0:
			index = int(order[0])
			keep.append(index)
			if order.size == 1:
				break

			rest = order[1:]
			ious = self._pairwise_iou(boxes[index], boxes[rest])
			order = rest[ious < iou_threshold]

		return np.asarray(keep, dtype=np.int32)

	def _pairwise_iou(self, box: np.ndarray, others: np.ndarray) -> np.ndarray:
		if others.size == 0:
			return np.empty((0,), dtype=np.float32)

		x1 = np.maximum(box[0], others[:, 0])
		y1 = np.maximum(box[1], others[:, 1])
		x2 = np.minimum(box[2], others[:, 2])
		y2 = np.minimum(box[3], others[:, 3])

		inter_w = np.maximum(0.0, x2 - x1)
		inter_h = np.maximum(0.0, y2 - y1)
		intersection = inter_w * inter_h

		box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
		other_areas = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(0.0, others[:, 3] - others[:, 1])
		union = box_area + other_areas - intersection
		union = np.maximum(union, 1e-9)
		return (intersection / union).astype(np.float32)

	def _postprocess_result(self, result, image_shape: tuple[int, int]) -> _SimpleResult:
		boxes, confidences, class_ids, masks = self._result_to_instance_arrays(result, image_shape)
		if boxes.shape[0] == 0:
			return self._empty_simple_result(image_shape)

		keep = self._instance_keep_indices(masks, confidences, image_shape)
		if not keep:
			return self._empty_simple_result(image_shape)

		boxes = boxes[keep]
		confidences = confidences[keep]
		class_ids = class_ids[keep]
		masks = masks[keep]

		if YOLO26_SEG_CONFIG.get("merge_fragment_masks", True):
			boxes, confidences, class_ids, masks = self._merge_fragment_instances(
				boxes, confidences, class_ids, masks, image_shape
			)

		masks = self._refine_instance_masks(boxes, masks)
		boxes, confidences, class_ids, masks = self._filter_instances_by_mask_area(boxes, confidences, class_ids, masks, image_shape)
		boxes, confidences, class_ids, masks = self._filter_background_blobs(boxes, confidences, class_ids, masks, image_shape)

		max_det = max(1, int(YOLO26_SEG_CONFIG["max_det"]))
		if boxes.shape[0] > max_det:
			order = np.argsort(confidences)[::-1][:max_det]
			boxes = boxes[order]
			confidences = confidences[order]
			class_ids = class_ids[order]
			masks = masks[order]

		return _SimpleResult(_SimpleBoxes(boxes, confidences, class_ids), _SimpleMasks(masks))

	def _empty_simple_result(self, image_shape: tuple[int, int]) -> _SimpleResult:
		height, width = image_shape
		empty_boxes = np.empty((0, 4), dtype=np.float32)
		empty_scores = np.empty((0,), dtype=np.float32)
		empty_classes = np.empty((0,), dtype=np.float32)
		empty_masks = np.zeros((0, height, width), dtype=bool)
		return _SimpleResult(_SimpleBoxes(empty_boxes, empty_scores, empty_classes), _SimpleMasks(empty_masks))

	def _result_to_instance_arrays(
		self,
		result,
		image_shape: tuple[int, int],
	) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		boxes, confidences, class_ids = self._extract_boxes_data(result)
		masks = self._extract_mask_array(getattr(result, "masks", None), image_shape)
		if boxes.shape[0] == 0 or masks.shape[0] == 0:
			return (
				np.empty((0, 4), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.zeros((0, image_shape[0], image_shape[1]), dtype=bool),
			)

		instance_count = min(boxes.shape[0], masks.shape[0])
		return (
			boxes[:instance_count].astype(np.float32),
			confidences[:instance_count].astype(np.float32),
			class_ids[:instance_count].astype(np.float32),
			masks[:instance_count].astype(bool),
		)

	def _instance_keep_indices(
		self,
		masks: np.ndarray,
		confidences: np.ndarray,
		image_shape: tuple[int, int],
	) -> list[int]:
		min_area = self._scaled_area_px("min_mask_area_px", image_shape)
		micro_area = max(min_area, self._scaled_area_px("micro_object_area_px", image_shape))
		tiny_area = max(micro_area + 1, self._scaled_area_px("tiny_object_area_px", image_shape))
		medium_area = max(tiny_area + 1, self._scaled_area_px("medium_object_area_px", image_shape))
		large_area = max(
			medium_area + 1,
			self._scaled_area_px("large_object_area_px", image_shape, int(YOLO26_SEG_CONFIG.get("small_object_area_px", medium_area + 1))),
		)
		large_conf = float(YOLO26_SEG_CONFIG["confidence_threshold"])
		micro_conf = float(YOLO26_SEG_CONFIG.get("micro_object_confidence_threshold", large_conf))
		tiny_conf = float(YOLO26_SEG_CONFIG.get("tiny_object_confidence_threshold", large_conf))
		medium_conf = float(YOLO26_SEG_CONFIG.get("medium_object_confidence_threshold", YOLO26_SEG_CONFIG.get("small_object_confidence_threshold", large_conf + 0.15)))
		height, width = image_shape
		image_area = max(1, height * width)
		huge_fraction = float(YOLO26_SEG_CONFIG.get("huge_object_mask_image_fraction", 0.15))
		huge_conf = float(YOLO26_SEG_CONFIG.get("huge_object_confidence_threshold", 0.55))
		oversized_fraction = float(YOLO26_SEG_CONFIG.get("oversized_object_mask_image_fraction", 0.20))
		oversized_conf = float(YOLO26_SEG_CONFIG.get("oversized_object_confidence_threshold", 0.70))

		keep: list[int] = []
		for index, mask in enumerate(masks):
			area = int(np.count_nonzero(mask))
			if area < min_area:
				continue
			confidence = float(confidences[index])
			if area >= large_area:
				required_conf = large_conf
			elif area >= medium_area:
				required_conf = medium_conf
			elif area >= micro_area:
				required_conf = tiny_conf if area >= tiny_area else micro_conf
			else:
				required_conf = micro_conf

			mask_fraction = area / image_area
			if mask_fraction >= oversized_fraction:
				required_conf = max(required_conf, oversized_conf)
			elif mask_fraction >= huge_fraction:
				required_conf = max(required_conf, huge_conf)

			if confidence < required_conf:
				continue
			keep.append(index)
		return keep

	def _merge_fragment_instances(
		self,
		boxes: np.ndarray,
		confidences: np.ndarray,
		class_ids: np.ndarray,
		masks: np.ndarray,
		image_shape: tuple[int, int],
	) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		if boxes.shape[0] <= 1:
			return boxes, confidences, class_ids, masks

		mask_iou_threshold = float(YOLO26_SEG_CONFIG.get("merge_mask_iou_threshold", 0.10))
		box_gap_px = float(YOLO26_SEG_CONFIG.get("merge_box_gap_px", 48))

		active = np.ones(boxes.shape[0], dtype=bool)
		merged_boxes = boxes.astype(np.float32, copy=True)
		merged_confidences = confidences.astype(np.float32, copy=True)
		merged_class_ids = class_ids.astype(np.float32, copy=True)
		merged_masks = masks.astype(bool, copy=True)

		while True:
			best_pair: tuple[int, int] | None = None
			best_score = -1.0
			active_indices = np.flatnonzero(active)
			for left_pos, left_index in enumerate(active_indices):
				for right_index in active_indices[left_pos + 1 :]:
					if int(merged_class_ids[left_index]) != int(merged_class_ids[right_index]):
						continue
					if not self._should_merge_fragment_masks(
						merged_masks[left_index],
						merged_masks[right_index],
						merged_boxes[left_index],
						merged_boxes[right_index],
						mask_iou_threshold,
						box_gap_px,
						image_shape,
					):
						continue
					score = self._mask_iou(merged_masks[left_index], merged_masks[right_index])
					if score > best_score:
						best_score = score
						best_pair = (int(left_index), int(right_index))

			if best_pair is None:
				break

			left_index, right_index = best_pair
			merged_masks[left_index] = np.logical_or(merged_masks[left_index], merged_masks[right_index])
			merged_boxes[left_index] = self._box_from_mask(merged_masks[left_index], merged_boxes[left_index])
			merged_confidences[left_index] = max(float(merged_confidences[left_index]), float(merged_confidences[right_index]))
			active[right_index] = False

		active_indices = np.flatnonzero(active)
		return (
			merged_boxes[active_indices],
			merged_confidences[active_indices],
			merged_class_ids[active_indices],
			merged_masks[active_indices],
		)

	def _should_merge_fragment_masks(
		self,
		mask_a: np.ndarray,
		mask_b: np.ndarray,
		box_a: np.ndarray,
		box_b: np.ndarray,
		mask_iou_threshold: float,
		box_gap_px: float,
		image_shape: tuple[int, int],
	) -> bool:
		image_area = max(1, image_shape[0] * image_shape[1])
		area_a = int(np.count_nonzero(mask_a))
		area_b = int(np.count_nonzero(mask_b))
		combined_area = int(np.count_nonzero(np.logical_or(mask_a, mask_b)))
		max_combined_fraction = float(YOLO26_SEG_CONFIG.get("merge_max_combined_mask_image_fraction", 0.12))
		if combined_area / image_area > max_combined_fraction:
			return False

		large_fraction = float(YOLO26_SEG_CONFIG.get("merge_large_mask_image_fraction", 0.08))
		large_min_iou = float(YOLO26_SEG_CONFIG.get("merge_large_mask_min_iou", 0.40))
		mask_iou = self._mask_iou(mask_a, mask_b)
		if area_a / image_area >= large_fraction or area_b / image_area >= large_fraction:
			return mask_iou >= large_min_iou

		if mask_iou >= mask_iou_threshold:
			return True
		if self._pairwise_iou(box_a, box_b[None, :])[0] >= 0.45:
			return combined_area / image_area <= max_combined_fraction
		if self._box_gap_px(box_a, box_b) > box_gap_px:
			return False
		return mask_iou >= 0.04

	def _mask_iou(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
		intersection = int(np.count_nonzero(np.logical_and(mask_a, mask_b)))
		if intersection == 0:
			return 0.0
		union = int(np.count_nonzero(np.logical_or(mask_a, mask_b)))
		return float(intersection / max(union, 1))

	def _box_gap_px(self, box_a: np.ndarray, box_b: np.ndarray) -> float:
		dx = 0.0
		if box_a[2] < box_b[0]:
			dx = float(box_b[0] - box_a[2])
		elif box_b[2] < box_a[0]:
			dx = float(box_a[0] - box_b[2])

		dy = 0.0
		if box_a[3] < box_b[1]:
			dy = float(box_b[1] - box_a[3])
		elif box_b[3] < box_a[1]:
			dy = float(box_a[1] - box_b[3])

		return float(np.hypot(dx, dy))

	def _box_from_mask(self, mask: np.ndarray, fallback_box: np.ndarray) -> np.ndarray:
		ys, xs = np.nonzero(mask)
		if ys.size == 0:
			return fallback_box.astype(np.float32, copy=True)
		return np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)

	def _is_background_blob_false_positive(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		confidence: float,
		image_shape: tuple[int, int],
	) -> bool:
		if not YOLO26_SEG_CONFIG.get("reject_background_blobs", True):
			return False

		height, width = image_shape
		image_area = max(1, height * width)
		mask_area = int(np.count_nonzero(mask))
		if mask_area <= 0:
			return False

		box_width = max(0.0, float(box[2] - box[0]))
		box_height = max(0.0, float(box[3] - box[1]))
		bbox_area = box_width * box_height
		if bbox_area <= 0:
			return False

		fill_ratio = mask_area / bbox_area
		bbox_fraction = bbox_area / image_area
		mask_fraction = mask_area / image_area
		min_bbox_fraction = float(YOLO26_SEG_CONFIG.get("reject_blob_min_bbox_image_fraction", 0.010))
		min_mask_fraction = float(YOLO26_SEG_CONFIG.get("reject_blob_min_mask_image_fraction", 0.015))
		min_fill = float(YOLO26_SEG_CONFIG.get("reject_blob_min_mask_fill_ratio", 0.68))
		keep_confidence = float(YOLO26_SEG_CONFIG.get("reject_blob_keep_confidence", 0.40))
		oversized_fraction = float(YOLO26_SEG_CONFIG.get("oversized_object_mask_image_fraction", 0.20))
		oversized_conf = float(YOLO26_SEG_CONFIG.get("oversized_object_confidence_threshold", 0.70))
		huge_fraction = float(YOLO26_SEG_CONFIG.get("huge_object_mask_image_fraction", 0.15))
		huge_conf = float(YOLO26_SEG_CONFIG.get("huge_object_confidence_threshold", 0.55))

		if mask_fraction >= oversized_fraction and confidence < oversized_conf:
			return True
		if mask_fraction >= huge_fraction and confidence < huge_conf:
			return True

		if confidence >= keep_confidence:
			return False

		large_mask_fraction = float(YOLO26_SEG_CONFIG.get("reject_blob_large_mask_image_fraction", 0.025))
		large_mask_max_conf = float(YOLO26_SEG_CONFIG.get("reject_blob_large_mask_max_confidence", 0.38))
		large_mask_min_fill = float(YOLO26_SEG_CONFIG.get("reject_blob_large_mask_min_fill_ratio", 0.50))
		if mask_fraction >= large_mask_fraction and fill_ratio >= large_mask_min_fill and confidence < large_mask_max_conf:
			return True

		classic_min_mask_fraction = float(
			YOLO26_SEG_CONFIG.get("reject_blob_classic_min_mask_image_fraction", 0.10)
		)
		if (
			fill_ratio >= min_fill
			and mask_fraction >= classic_min_mask_fraction
			and (bbox_fraction >= min_bbox_fraction or mask_fraction >= min_mask_fraction)
			and confidence < keep_confidence
		):
			return True

		return (
			bbox_fraction >= min_bbox_fraction * 1.5
			and fill_ratio >= min_fill - 0.08
			and mask_fraction >= classic_min_mask_fraction
			and confidence < 0.28
		)

	def _mask_area_fill_centroid(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		image_shape: tuple[int, int],
	) -> tuple[int, float, float, float] | None:
		height, width = image_shape
		ys, xs = np.nonzero(mask)
		if ys.size == 0:
			return None

		mask_area = int(ys.size)
		box_width = max(1.0, float(box[2] - box[0]))
		box_height = max(1.0, float(box[3] - box[1]))
		fill_ratio = mask_area / (box_width * box_height)
		centroid_x = float(xs.mean()) / max(width, 1)
		centroid_y = float(ys.mean()) / max(height, 1)
		return mask_area, fill_ratio, centroid_x, centroid_y

	def _is_gravel_pebble_false_positive(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		confidence: float,
		image_shape: tuple[int, int],
	) -> bool:
		if not YOLO26_SEG_CONFIG.get("reject_gravel_pebbles", True):
			return False

		stats = self._mask_area_fill_centroid(mask, box, image_shape)
		if stats is None:
			return False

		mask_area, fill_ratio, centroid_x, centroid_y = stats
		max_cx = float(YOLO26_SEG_CONFIG.get("reject_gravel_max_cx_fraction", 0.17))
		max_cy = float(YOLO26_SEG_CONFIG.get("reject_gravel_max_cy_fraction", 0.30))
		if centroid_x > max_cx or centroid_y > max_cy:
			return False

		max_area = self._scaled_area_px("reject_gravel_max_area_px", image_shape, 10000)
		if mask_area > max_area:
			return False

		max_confidence = float(YOLO26_SEG_CONFIG.get("reject_gravel_max_confidence", 0.34))
		if confidence >= max_confidence:
			return False

		min_fill = float(YOLO26_SEG_CONFIG.get("reject_gravel_min_fill_ratio", 0.58))
		return fill_ratio >= min_fill

	def _is_compact_pebble_false_positive(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		confidence: float,
		image_shape: tuple[int, int],
	) -> bool:
		if not YOLO26_SEG_CONFIG.get("reject_compact_pebbles", True):
			return False

		stats = self._mask_area_fill_centroid(mask, box, image_shape)
		if stats is None:
			return False

		mask_area, fill_ratio, _, _ = stats
		max_area = self._scaled_area_px("reject_compact_pebble_max_area_px", image_shape, 10000)
		if mask_area > max_area:
			return False

		max_confidence = float(YOLO26_SEG_CONFIG.get("reject_compact_pebble_max_confidence", 0.25))
		if confidence >= max_confidence:
			return False

		min_fill = float(YOLO26_SEG_CONFIG.get("reject_compact_pebble_min_fill_ratio", 0.60))
		return fill_ratio >= min_fill

	def _is_low_conf_speck_false_positive(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		confidence: float,
		image_shape: tuple[int, int],
	) -> bool:
		if not YOLO26_SEG_CONFIG.get("reject_low_conf_specks", True):
			return False

		stats = self._mask_area_fill_centroid(mask, box, image_shape)
		if stats is None:
			return False

		mask_area, _, _, _ = stats
		max_area = self._scaled_area_px("reject_speck_max_area_px", image_shape, 6000)
		if mask_area > max_area:
			return False

		max_confidence = float(YOLO26_SEG_CONFIG.get("reject_speck_max_confidence", 0.12))
		return confidence < max_confidence

	def _is_pebble_false_positive(
		self,
		mask: np.ndarray,
		box: np.ndarray,
		confidence: float,
		image_shape: tuple[int, int],
	) -> bool:
		return (
			self._is_gravel_pebble_false_positive(mask, box, confidence, image_shape)
			or self._is_compact_pebble_false_positive(mask, box, confidence, image_shape)
			or self._is_low_conf_speck_false_positive(mask, box, confidence, image_shape)
		)

	def _filter_background_blobs(
		self,
		boxes: np.ndarray,
		confidences: np.ndarray,
		class_ids: np.ndarray,
		masks: np.ndarray,
		image_shape: tuple[int, int],
	) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		if masks.size == 0:
			return boxes, confidences, class_ids, masks

		keep = [
			index
			for index, (mask, box, confidence) in enumerate(zip(masks, boxes, confidences))
			if not self._is_background_blob_false_positive(mask, box, float(confidence), image_shape)
			and not self._is_pebble_false_positive(mask, box, float(confidence), image_shape)
		]
		if not keep:
			return (
				np.empty((0, 4), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.zeros((0, masks.shape[1], masks.shape[2]), dtype=bool),
			)

		keep_array = np.asarray(keep, dtype=np.int32)
		return boxes[keep_array], confidences[keep_array], class_ids[keep_array], masks[keep_array]

	def _append_tiled_small_recall(
		self,
		model,
		image: np.ndarray,
		device: str,
		class_ids: list[int] | None,
		result: _SimpleResult,
	) -> _SimpleResult:
		image_shape = image.shape[:2]
		recall_conf = float(YOLO26_SEG_CONFIG.get("small_recall_confidence_floor", 0.035))
		max_recall_area = max(1, self._scaled_area_px("small_recall_max_area_px", image_shape, 6500))

		recall_result, _ = self._predict_tiled(
			model,
			image,
			device,
			class_ids,
			confidence=recall_conf,
			max_instance_area=max_recall_area,
		)

		candidate_boxes, candidate_confidences, candidate_class_ids, candidate_masks = self._result_to_instance_arrays(
			recall_result,
			image_shape,
		)
		if candidate_boxes.shape[0] == 0:
			return result

		existing_boxes, existing_confidences, existing_class_ids, existing_masks = self._result_to_instance_arrays(result, image_shape)
		merged_boxes = existing_boxes
		merged_confidences = existing_confidences
		merged_class_ids = existing_class_ids
		merged_masks = existing_masks

		for index in range(candidate_boxes.shape[0]):
			raw_mask = candidate_masks[index]
			area = int(np.count_nonzero(raw_mask))
			if area < self._scaled_area_px("min_mask_area_px", image_shape) or area > max_recall_area:
				continue

			confidence = float(candidate_confidences[index])
			keep_indices = self._instance_keep_indices(
				raw_mask[None, ...],
				np.asarray([confidence], dtype=np.float32),
				image_shape,
			)
			if not keep_indices:
				continue

			if self._is_background_blob_false_positive(raw_mask, candidate_boxes[index], confidence, image_shape):
				continue
			if self._is_pebble_false_positive(raw_mask, candidate_boxes[index], confidence, image_shape):
				continue

			if merged_masks.shape[0]:
				overlap = max(self._mask_iou(raw_mask, existing_mask) for existing_mask in merged_masks)
				if overlap >= 0.18:
					continue

			mask = self._refine_single_mask(raw_mask, candidate_boxes[index])
			if int(np.count_nonzero(mask)) < self._scaled_area_px("min_mask_area_px", image_shape):
				continue

			merged_boxes = np.vstack([merged_boxes, candidate_boxes[index : index + 1].astype(np.float32)])
			merged_confidences = np.concatenate([merged_confidences, np.asarray([confidence], dtype=np.float32)])
			merged_class_ids = np.concatenate([merged_class_ids, np.asarray([candidate_class_ids[index]], dtype=np.float32)])
			if merged_masks.shape[0] == 0:
				merged_masks = mask[None, ...]
			else:
				merged_masks = np.concatenate([merged_masks, mask[None, ...]])

		if merged_boxes.shape[0] == existing_boxes.shape[0]:
			return result

		merged_boxes, merged_confidences, merged_class_ids, merged_masks = self._filter_instances_by_mask_area(
			merged_boxes,
			merged_confidences,
			merged_class_ids,
			merged_masks,
			image_shape,
		)
		merged_boxes, merged_confidences, merged_class_ids, merged_masks = self._filter_background_blobs(
			merged_boxes,
			merged_confidences,
			merged_class_ids,
			merged_masks,
			image_shape,
		)
		if merged_masks.shape[0] == 0:
			return result

		max_det = max(1, int(YOLO26_SEG_CONFIG["max_det"]))
		if merged_boxes.shape[0] > max_det:
			order = np.argsort(merged_confidences)[::-1][:max_det]
			merged_boxes = merged_boxes[order]
			merged_confidences = merged_confidences[order]
			merged_class_ids = merged_class_ids[order]
			merged_masks = merged_masks[order]

		return _SimpleResult(_SimpleBoxes(merged_boxes, merged_confidences, merged_class_ids), _SimpleMasks(merged_masks))

	def _append_small_object_recall(
		self,
		model,
		image: np.ndarray,
		device: str,
		class_ids: list[int] | None,
		result: _SimpleResult,
	) -> _SimpleResult:
		recall_conf = float(YOLO26_SEG_CONFIG.get("small_recall_confidence_floor", 0.04))
		image_shape = image.shape[:2]
		max_recall_area = max(1, self._scaled_area_px("small_recall_max_area_px", image_shape, 420))

		recall_results = self._run_model_predict(
			model,
			image,
			device,
			class_ids,
			imgsz=int(YOLO26_SEG_CONFIG["image_size"]),
			confidence=recall_conf,
		)
		if not recall_results:
			return result

		candidate_boxes, candidate_confidences, candidate_class_ids = self._extract_boxes_data(recall_results[0])
		candidate_masks = self._extract_mask_array(getattr(recall_results[0], "masks", None), image_shape)
		if candidate_boxes.shape[0] == 0 or candidate_masks.shape[0] == 0:
			return result

		existing_boxes, existing_confidences, existing_class_ids, existing_masks = self._result_to_instance_arrays(result, image_shape)
		merged_boxes = existing_boxes
		merged_confidences = existing_confidences
		merged_class_ids = existing_class_ids
		merged_masks = existing_masks

		instance_count = min(candidate_boxes.shape[0], candidate_masks.shape[0])
		for index in range(instance_count):
			raw_mask = candidate_masks[index]
			area = int(np.count_nonzero(raw_mask))
			if area < self._scaled_area_px("min_mask_area_px", image_shape) or area > max_recall_area:
				continue

			confidence = float(candidate_confidences[index])
			keep_indices = self._instance_keep_indices(
				raw_mask[None, ...],
				np.asarray([confidence], dtype=np.float32),
				image_shape,
			)
			if not keep_indices:
				continue

			if merged_masks.shape[0]:
				overlap = max(self._mask_iou(raw_mask, existing_mask) for existing_mask in merged_masks)
				if overlap >= 0.22:
					continue

			mask = self._refine_single_mask(raw_mask, candidate_boxes[index])
			if int(np.count_nonzero(mask)) < self._scaled_area_px("min_mask_area_px", image_shape):
				continue

			merged_boxes = np.vstack([merged_boxes, candidate_boxes[index : index + 1].astype(np.float32)])
			merged_confidences = np.concatenate([merged_confidences, np.asarray([confidence], dtype=np.float32)])
			merged_class_ids = np.concatenate([merged_class_ids, np.asarray([candidate_class_ids[index]], dtype=np.float32)])
			if merged_masks.shape[0] == 0:
				merged_masks = mask[None, ...]
			else:
				merged_masks = np.concatenate([merged_masks, mask[None, ...]])

		if merged_boxes.shape[0] == existing_boxes.shape[0]:
			return result

		merged_boxes, merged_confidences, merged_class_ids, merged_masks = self._filter_instances_by_mask_area(
			merged_boxes,
			merged_confidences,
			merged_class_ids,
			merged_masks,
			image_shape,
		)
		merged_boxes, merged_confidences, merged_class_ids, merged_masks = self._filter_background_blobs(
			merged_boxes,
			merged_confidences,
			merged_class_ids,
			merged_masks,
			image_shape,
		)
		if merged_masks.shape[0] == 0:
			return result

		max_det = max(1, int(YOLO26_SEG_CONFIG["max_det"]))
		if merged_boxes.shape[0] > max_det:
			order = np.argsort(merged_confidences)[::-1][:max_det]
			merged_boxes = merged_boxes[order]
			merged_confidences = merged_confidences[order]
			merged_class_ids = merged_class_ids[order]
			merged_masks = merged_masks[order]

		return _SimpleResult(_SimpleBoxes(merged_boxes, merged_confidences, merged_class_ids), _SimpleMasks(merged_masks))

	def _refine_instance_masks(self, boxes: np.ndarray, masks: np.ndarray) -> np.ndarray:
		if masks.size == 0 or not YOLO26_SEG_CONFIG.get("mask_refinement", True):
			return masks

		refined = np.zeros_like(masks, dtype=bool)
		for index, (box, mask) in enumerate(zip(boxes, masks)):
			refined[index] = self._refine_single_mask(mask, box)
		return refined

	def _refine_single_mask(self, mask: np.ndarray, box: np.ndarray) -> np.ndarray:
		if mask.size == 0:
			return mask.astype(bool, copy=False)

		working = mask.astype(bool, copy=True)
		area = int(np.count_nonzero(working))
		image_shape = working.shape[:2]
		medium_area = self._scaled_area_px("mask_erode_medium_area_px", image_shape, 500)

		# Мелкие объекты (окурки) не трогаем — только крупные и средние маски.
		if area < medium_area:
			return working

		if YOLO26_SEG_CONFIG.get("mask_clip_to_box", True):
			inset = max(0, int(YOLO26_SEG_CONFIG.get("mask_box_inset_px", 0)))
			height, width = working.shape
			x1 = int(np.clip(np.floor(box[0]) + inset, 0, width - 1))
			y1 = int(np.clip(np.floor(box[1]) + inset, 0, height - 1))
			x2 = int(np.clip(np.ceil(box[2]) - inset, x1 + 1, width))
			y2 = int(np.clip(np.ceil(box[3]) - inset, y1 + 1, height))
			clipped = np.zeros_like(working)
			clipped[y1:y2, x1:x2] = working[y1:y2, x1:x2]
			working = clipped

		erode_px = max(0, int(YOLO26_SEG_CONFIG.get("mask_erode_px", 0)))
		large_area = max(medium_area + 1, self._scaled_area_px("mask_erode_large_area_px", image_shape, 1200))
		if area >= large_area:
			erode_px = max(erode_px, int(YOLO26_SEG_CONFIG.get("mask_erode_large_px", erode_px)))
		else:
			erode_px = max(erode_px, int(YOLO26_SEG_CONFIG.get("mask_erode_medium_px", erode_px)))

		if erode_px > 0 and np.any(working):
			kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
			working = cv2.erode(working.astype(np.uint8), kernel, iterations=1).astype(bool)

		return working

	def _filter_instances_by_mask_area(
		self,
		boxes: np.ndarray,
		confidences: np.ndarray,
		class_ids: np.ndarray,
		masks: np.ndarray,
		image_shape: tuple[int, int],
	) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		min_area = self._scaled_area_px("min_mask_area_px", image_shape)
		if masks.size == 0:
			return boxes, confidences, class_ids, masks

		keep = [index for index, mask in enumerate(masks) if int(np.count_nonzero(mask)) >= min_area]
		if not keep:
			return (
				np.empty((0, 4), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.empty((0,), dtype=np.float32),
				np.zeros((0, masks.shape[1], masks.shape[2]), dtype=bool),
			)

		keep_array = np.asarray(keep, dtype=np.int32)
		return boxes[keep_array], confidences[keep_array], class_ids[keep_array], masks[keep_array]

	def _summarize_prediction(self, image: np.ndarray, result, inference_ms: float, side: str) -> dict[str, Any]:
		boxes = getattr(result, "boxes", None)
		masks = getattr(result, "masks", None)
		mask_array = self._extract_mask_array(masks, image.shape[:2])
		mask_canvas = self._build_mask_canvas(image.shape, mask_array)
		overlay = self._build_overlay(result, image, mask_canvas)

		if boxes is None:
			box_array = np.empty((0, 4), dtype=np.float32)
			confidences = np.empty((0,), dtype=np.float32)
			class_ids = np.empty((0,), dtype=np.int32)
		else:
			box_array = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
			confidences = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
			class_ids = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

		mask_area_px = int(np.count_nonzero(np.any(mask_array, axis=0))) if mask_array.size else 0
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

	def _extract_mask_array(self, masks, image_shape: tuple[int, int]) -> np.ndarray:
		if masks is None or getattr(masks, "data", None) is None:
			return np.zeros((0, image_shape[0], image_shape[1]), dtype=bool)

		target_h, target_w = image_shape
		mask_data = masks.data
		if hasattr(mask_data, "detach"):
			mask_data = mask_data.detach()
		if hasattr(mask_data, "cpu"):
			mask_data = mask_data.cpu()
		mask_array = mask_data.numpy() if hasattr(mask_data, "numpy") else np.asarray(mask_data)
		if mask_array.ndim == 2:
			mask_array = mask_array[None, ...]
		if mask_array.ndim != 3:
			return np.zeros((0, target_h, target_w), dtype=bool)

		if mask_array.shape[1] != target_h or mask_array.shape[2] != target_w:
			resized_masks = np.zeros((mask_array.shape[0], target_h, target_w), dtype=np.float32)
			for index, mask in enumerate(mask_array):
				resized_masks[index] = cv2.resize(mask.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
			mask_array = resized_masks

		threshold = float(YOLO26_SEG_CONFIG.get("mask_probability_threshold_small", 0.48))
		return (mask_array > threshold).astype(bool)

	def _sum_box_areas(self, box_array: np.ndarray) -> float:
		if box_array.size == 0:
			return 0.0
		widths = np.maximum(0.0, box_array[:, 2] - box_array[:, 0])
		heights = np.maximum(0.0, box_array[:, 3] - box_array[:, 1])
		return float(np.sum(widths * heights))

	def _build_mask_canvas(self, image_shape: tuple[int, int, int], mask_array: np.ndarray) -> np.ndarray:
		height, width = image_shape[:2]
		canvas = np.zeros((height, width, 3), dtype=np.uint8)
		if mask_array.size == 0:
			return canvas

		for index, mask in enumerate(mask_array):
			color = self._palette_color(index)
			canvas[mask] = color

		return canvas

	def _palette_color(self, index: int) -> np.ndarray:
		return np.array(
			[
				(index * 53) % 255,
				(index * 97 + 80) % 255,
				(index * 193 + 40) % 255,
			],
			dtype=np.uint8,
		)

	def _build_overlay(self, result, image: np.ndarray, mask_canvas: np.ndarray) -> np.ndarray:
		base = image.copy()
		if mask_canvas.size == 0 or not np.any(mask_canvas):
			return base
		return blend_with_alpha(base, mask_canvas, float(YOLO26_SEG_CONFIG["mask_alpha"]))

	def _build_diff_preview(self, before_img: np.ndarray, after_img: np.ndarray) -> np.ndarray:
		if before_img.shape[:2] != after_img.shape[:2]:
			before_img = cv2.resize(before_img, (after_img.shape[1], after_img.shape[0]), interpolation=cv2.INTER_AREA)
		diff = cv2.absdiff(before_img, after_img)
		diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
		heatmap = cv2.applyColorMap(diff_gray, int(YOLO26_SEG_CONFIG["colormap"]))
		return blend_with_alpha(after_img, heatmap, 0.45)

	def _compose_preview(
		self,
		before_img: np.ndarray,
		after_img: np.ndarray,
		before_overlay: np.ndarray,
		after_overlay: np.ndarray,
		diff_preview: np.ndarray,
		has_any_detections: bool,
	) -> np.ndarray:
		cell_w = max(1, int(YOLO26_SEG_CONFIG["preview_max_width"]) // 2)
		cell_h = max(1, int(YOLO26_SEG_CONFIG["preview_max_height"]) // 2)
		fallback_title = "Diff fallback" if not has_any_detections else "Overlay note"
		fallback_panel = annotate_panel(resize_if_too_large(diff_preview, cell_w, cell_h), fallback_title)

		panels = [
			annotate_panel(resize_if_too_large(before_img, cell_w, cell_h), "Before"),
			annotate_panel(resize_if_too_large(after_img, cell_w, cell_h), "After"),
			annotate_panel(resize_if_too_large(before_overlay, cell_w, cell_h), "Before overlay"),
			annotate_panel(resize_if_too_large(after_overlay, cell_w, cell_h), "After overlay"),
		]
		if not has_any_detections:
			panels[2] = annotate_panel(resize_if_too_large(fallback_panel, cell_w, cell_h), "No masks detected")
			panels[3] = annotate_panel(resize_if_too_large(fallback_panel, cell_w, cell_h), "No masks detected")
		panels = [pad_to_size(panel, cell_w, cell_h) for panel in panels]
		top = np.hstack([panels[0], panels[1]])
		bottom = np.hstack([panels[2], panels[3]])
		grid = np.vstack([top, bottom])
		return resize_if_too_large(
			grid,
			max_width=int(YOLO26_SEG_CONFIG["preview_max_width"]),
			max_height=int(YOLO26_SEG_CONFIG["preview_max_height"]),
		)

	def _prepare_output_dir(self, before: Path, after: Path) -> Path:
		results_root = Path(__file__).resolve().parent.parent.parent / "results"
		safe_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		pair_name = self._pair_folder_name(before, after)
		output_dir = results_root / self.method_id / f"{safe_stamp}__{pair_name}"
		output_dir.mkdir(parents=True, exist_ok=True)
		return output_dir

	def _pair_folder_name(self, before: Path, after: Path) -> str:
		before_parent = before.parent.name.strip() or "pair"
		after_parent = after.parent.name.strip() or "pair"
		if before.parent == after.parent:
			return self._sanitize_folder_component(before_parent)
		if before_parent == after_parent:
			return self._sanitize_folder_component(before_parent)
		return self._sanitize_folder_component(f"{before_parent}_and_{after_parent}")

	def _sanitize_folder_component(self, value: str) -> str:
		return sanitize_folder_component(value)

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

		write_image(paths["before_overlay"], before_overlay)
		write_image(paths["after_overlay"], after_overlay)
		write_image(paths["before_masks"], before_mask_canvas)
		write_image(paths["after_masks"], after_mask_canvas)
		write_image(paths["preview"], preview)

		return paths
