"""YOLO26-seg inference and training configuration."""
from __future__ import annotations

import os
import cv2
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# Переопределение весов через окружение: нужно для сравнения чекпоинтов
# (кластерные прогоны P1/P3, локальные замеры скорости) без правки этого файла.
#   YOLO26_SEG_WEIGHTS=/path/to/best.pt python tools/eval_cv.py --methods yolo26_seg
_WEIGHTS_ENV = os.environ.get("YOLO26_SEG_WEIGHTS")
# Поставляемые веса с 25.10.2026 — p16_full_s0 (наши данные + DWSD + BePLi).
#
# Решили кросс-валидации по сценам (P24/P27/P25/P28): на сценах, которых модель не видела,
# рецепт с BePLi даёт IoU 0.587 против 0.480 (p = 0.001, лучше во всех пяти фолдах) и
# вердикт 0.825 против 0.776. Готовые модели на 55 парах этого не показывали (0.701 против
# 0.677), потому что p4_mix сильнее запоминает обучающие сцены.
#
# ЛИЦЕНЗИЯ: BePLi v2 — CC BY-NC-SA 4.0, веса считаются производными. Только некоммерческое
# использование; при распространении весов — та же лицензия и указание источника
# (doi 10.17882/96963). Для коммерческого варианта вернуть p4_mix_s0 (CC BY 4.0) через
# YOLO26_SEG_WEIGHTS — история выбора ниже.
#
# --- прежний выбор (17.09.2026), p4_mix_s0 ---
# Почему именно p4_mix_s0, а не кандидат с лучшим IoU:
#   IoU 0.6074 против 0.5825 у p2_c6_s1 — лучше;
#   сбалансированная точность 0.808 против 0.817 — разница 0.009, то есть шум;
#   обучение устойчиво: два сида дали разброс 0.007 против 0.074 у обучения
#     только на наших данных (заслуга подмешанного DWSD);
#   детектор реже слеп на снимке "до": 10-й процентиль уверенности 0.276 против
#     0.000, evidence-гейт ошибочно отсекает 9 настоящих уборок из 70 против 12.
#
# p4_ours_only_s1 имеет лучший IoU (0.6341), но это единственный удачный сид
# конфигурации, чьё среднее по четырём сидам худшее из трёх размеров (0.4687)
# и включает развалившийся прогон. Брать рекордный прогон — значит брать везение.
_WEIGHTS_DEFAULT = _ROOT / "weights" / "p16_full_s0_best.pt"
_WEIGHTS_PATH = Path(_WEIGHTS_ENV) if _WEIGHTS_ENV else _WEIGHTS_DEFAULT


def _env_num(name: str, default, cast):
    """Числовое переопределение из окружения; при мусоре в переменной — значение по умолчанию.

    Нужно только для параметров тайлинга: они прямо задают цену инференса
    (число тайлов линейно в цене), и глава об оптимизации требует замеров
    IoU/времени по сетке значений без правки этого файла на кластере.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


# Перекрытие тайлов: 0.30 -> 0.15 даёт 12 тайлов вместо 15 (-20 % времени).
# Цена в IoU измеряется прогоном eval_cv по сетке, см. jobs/p9_tiling.sh.
_TILE_OVERLAP = _env_num("YOLO26_TILE_OVERLAP", 0.30, float)
# Батч тайлов: при m/1280 batch 4 занимает 2.93 из 8 ГБ, место есть на 8-12.
_TILE_BATCH = _env_num("YOLO26_TILE_BATCH", 4, int)

# Фильтры ложных срабатываний. 24.09.2026 выяснилось, что на сценах-навалах (мусор
# занимает 13-45 % кадра) именно они, а не модель, дают IoU около нуля: модель навал
# видит, а фильтры выбрасывают его маску как «огромную» и как «крупный однородный блоб».
# На восьми таких сценах выключение обеих групп подняло IoU с 0.056 до 0.467, на хороших
# сценах потеря 0.006.
#   YOLO26_HUGE_FILTER=0        — не ограничивать «огромные» и «сверхкрупные» маски
#   YOLO26_LARGE_BLOB_FILTERS=0 — не выбрасывать крупные однородные пятна (background, flat)
#   YOLO26_SMALL_BLOB_FILTERS=0 — не выбрасывать камешки и крапинки (pebble, speck)
#   YOLO26_BLOB_FILTERS=0       — обе группы блоб-фильтров сразу
# Блоб-фильтры разделены, потому что делают противоположную работу: крупные режут
# навалы, мелкие защищают сцены с рассыпанным мусором от ложных пятен на траве.
#
# 26.09.2026 поставка переключена: «огромные» и крупные блоб-фильтры ВЫКЛЮЧЕНЫ,
# мелкие (камешки, крапинки) оставлены. Замер на 55 сценах, веса p4_mix_s0:
#   маски   IoU 0.6074 -> 0.6774, Уилкоксон p = 0.028, хуже стала 1 сцена из 55
#   вердикт сбаланс. 0.806 -> 0.829, специфичность 0.887 -> 0.919,
#           ложные отказы гейта 9 -> 7, ни одна подметрика не ухудшилась
#           (McNemar 4:1, p = 0.375 — направление, но не доказательство)
# Цена: сцена 11 — жёлтый стол для пикника снова размечается как мусор
# (точность 0.90 -> 0.70). Прежнее поведение: YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1.
_HUGE_FILTER = _env_num("YOLO26_HUGE_FILTER", 0, int) != 0
_BLOB_ALL = _env_num("YOLO26_BLOB_FILTERS", 1, int) != 0
_LARGE_BLOB = _env_num("YOLO26_LARGE_BLOB_FILTERS", 0, int) != 0
_SMALL_BLOB = _env_num("YOLO26_SMALL_BLOB_FILTERS", int(_BLOB_ALL), int) != 0

# Увеличение маленьких снимков перед инференсом. Навалы 9, 15, 10 — снимки 521-1080 px,
# их не режут на тайлы, а модель училась на тайлах 12-Мп фото в родном масштабе.
# Увеличение до порога тайлинга (1600) и выше включает ту же дорожку, что при обучении.
#   YOLO26_SMALL_UPSCALE=1        — включить
#   YOLO26_MIN_INFER_SIDE=1920    — до какой длинной стороны увеличивать
_SMALL_UPSCALE = _env_num("YOLO26_SMALL_UPSCALE", 0, int) != 0
_MIN_INFER_SIDE = _env_num("YOLO26_MIN_INFER_SIDE", 1920, int)

# Nepokryté kúsky objektu (26.10.2026, experiments.md). Detektor niekedy rozdelí jeden
# objekt na dve inštancie, ktoré sa len dotýkajú (IoU masiek 0), takže zlučovanie ich
# nespojí a malý kúsok s nízkou istotou potom zmaže filter kamienkov/smietok.
#   YOLO26_MERGE_TOUCHING=1     — zlučovať aj dotýkajúce sa úlomky (dilatácia menšej masky
#                                 o ~3 px pri 1024 px, škálované s rozlíšením, rovnako aj
#                                 medzera boxov) a malú inštanciu pri istom väčšom objekte
#                                 nemazať filtrom kamienkov, ale pripojiť k nemu
#   YOLO26_TILE_MASK_UNION=1    — pri NMS dlaždíc nezahadzovať masku potlačeného duplikátu,
#                                 ale pridať ju (OR) k víťazovi; objekt prerezaný hranou
#                                 dlaždice tak nestratí časť
# MERGE_TOUCHING je od 26.10.2026 zapnuté (55 dvojíc: IoU 0.703 → 0.708, 6 scén lepších,
# žiadna horšia, výsledky bez zmeny); vypnúť sa dá YOLO26_MERGE_TOUCHING=0.
#   YOLO26_MERGE_TOUCHING_RESCUE=1 — aj úlomky vyradené filtrom plochy + istoty sa pripoja
#                                 k dotýkajúcej sa istej inštancii
# Pôvodné TILE_MASK_UNION (16 scén lepších / 16 horších) a RESCUE (11 / 6) boli prísne
# obmedzené (v2, 26.10.2026): zjednotenie dlaždíc pridá len pixely za prerezanou vnútornou
# hranou dlaždice víťaza (časť, ktorú víťaz nevidel), záchrana len úlomky s istotou ≥ 0.08,
# ktoré z väčšej časti neležia v kotve (inak ide o duplikát kotvy). Proti merge_touching na
# 55 dvojiciach: IoU 0.7075 → 0.7170 (sweep), 11 scén lepších, 2 horšie o ≤ 0.001
# (11: −0.0010, 26: −0.0006), FP inštancií 34 → 34, objektov pokrytých ≥ 90 % 208 → 212,
# žiadny objekt nestratil pokrytie ≥ 30 %. Preto obe od 26.10.2026 zapnuté; vypnúť sa dajú
# YOLO26_TILE_MASK_UNION=0 a YOLO26_MERGE_TOUCHING_RESCUE=0 (pôvodné neobmedzené správanie:
# tile_mask_union_beyond_tile_only=False, merge_touching_rescue_max_overlap=None,
# merge_touching_rescue_min_confidence=0.0).
_MERGE_TOUCHING = _env_num("YOLO26_MERGE_TOUCHING", 1, int) != 0
_TILE_MASK_UNION = _env_num("YOLO26_TILE_MASK_UNION", 1, int) != 0
_MERGE_TOUCHING_RESCUE = _env_num("YOLO26_MERGE_TOUCHING_RESCUE", 1, int) != 0

YOLO26_SEG_CONFIG: dict = {
    # --- Model ---
    "model_name": "yolo26m-seg.pt",
    # Custom fine-tune (TACO -> !masks_for_training). The TACO-only checkpoint
    # scored far worse on the custom validation scenes (mean IoU 0.28 vs 0.55).
    "weights_path": _WEIGHTS_PATH,

    # --- TACO export (False during inference; set True explicitly for training) ---
    "dataset_root": _ROOT / "datasets" / "TACO",
    "dataset_export_subdir": "yolo_seg",
    "dataset_annotations_names": ["annotations.json", "annotations_unofficial.json"],
    "dataset_single_class_name": "trash",
    "prepare_taco_export": False,
    "split_train_ratio": 0.8,
    "split_val_ratio": 0.1,

    # --- Inference thresholds ---
    "confidence_threshold": 0.12,
    "predict_confidence_floor": 0.05,
    # Size tiers (area in px at reference_side=1024; scaled up for larger images)
    "micro_object_area_px": 100,
    "micro_object_confidence_threshold": 0.05,
    "tiny_object_area_px": 280,
    "tiny_object_confidence_threshold": 0.20,
    "medium_object_area_px": 850,
    "medium_object_confidence_threshold": 0.30,
    "large_object_area_px": 3200,
    "iou_threshold": 0.45,
    "max_det": 300,
    "area_threshold_reference_side": 1024,
    "min_mask_area_px": 55,

    # Oversized / huge cap
    "huge_object_mask_image_fraction": 0.15 if _HUGE_FILTER else 1.1,
    "huge_object_confidence_threshold": 0.55,
    "oversized_object_mask_image_fraction": 0.20 if _HUGE_FILTER else 1.1,
    "oversized_object_confidence_threshold": 0.70,

    # --- Input ---
    "image_size": 1280,
    "retina_masks": True,
    "retina_masks_max_image_side": 2048,
    "small_image_upscale": _SMALL_UPSCALE,
    "min_inference_image_side": _MIN_INFER_SIDE,

    # --- Tiling ---
    "tile_inference_mode": "auto",
    "tile_min_image_side": 1600,
    "tile_size": 1280,
    "tile_overlap_ratio": _TILE_OVERLAP,  # 0.45 -> 0.30: fewer tiles, NMS handles seams
    "tile_predict_image_size": 1280,
    "tile_max_tiles": 500,
    "tile_nms_iou": 0.55,
    "tile_min_mask_area_px": 55,
    "tile_batch_size": _TILE_BATCH,      # GPU batch for tile groups
    # Zjednotenie masiek pri NMS dlaždíc (YOLO26_TILE_MASK_UNION): potlačená maska sa
    # pridá k víťazovi, ak ju z väčšej časti obsahuje alebo ak sa boxy prekrývajú nad prah NMS.
    "tile_mask_union": _TILE_MASK_UNION,
    "tile_mask_union_min_containment": 0.5,
    # Prísnejšie zjednotenie: pridať len pixely za vnútornou hranou dlaždice víťaza, ktorej sa
    # maska víťaza dotýka (pás `edge_band_px`), a len časť súvislú s víťazom.
    "tile_mask_union_beyond_tile_only": True,
    "tile_mask_union_edge_band_px": 4,

    # --- Mask refinement ---
    # Erosion/inset disabled: it systematically shaved object boundaries
    # (GT-mask eval: mean IoU 0.555 -> 0.588 without erosion).
    "mask_probability_threshold": 0.62,
    "mask_probability_threshold_small": 0.48,
    "mask_refinement": True,
    "mask_clip_to_box": True,
    "mask_box_inset_px": 0,
    "mask_erode_px": 0,
    "mask_erode_medium_area_px": 500,
    "mask_erode_medium_px": 0,
    "mask_erode_large_area_px": 1200,
    "mask_erode_large_px": 0,
    # Zaplnenie uzavretých dier v maske inštancie (najviac tento podiel jej plochy).
    "fill_mask_holes": False,
    "fill_mask_holes_max_fraction": 0.25,

    # --- Fragment merging ---
    "merge_fragment_masks": True,
    "merge_mask_iou_threshold": 0.15,
    "merge_box_gap_px": 28,
    "merge_max_combined_mask_image_fraction": 0.12 if _HUGE_FILTER else 1.1,
    "merge_large_mask_image_fraction": 0.08,
    "merge_large_mask_min_iou": 0.40,
    # Zlučovanie dotýkajúcich sa úlomkov (YOLO26_MERGE_TOUCHING). Polomer dilatácie aj medzera
    # boxov sú v px pri 1024 px a škálujú sa lineárne so stranou snímky (sqrt(_area_scale)).
    "merge_touching": _MERGE_TOUCHING,
    "merge_touching_dilate_px": 3,
    # Malá inštancia, ktorú by zmazal filter kamienkov/smietok, sa zachová (pripojí), ak sa
    # dotýka väčšej inštancie s istotou aspoň takouto; None = confidence_threshold (prah veľkých).
    "merge_touching_anchor_min_confidence": None,
    # Rozšírenie: aj inštancie vyradené v kroku 1 (nízka istota na svoju veľkosť) sa pripoja
    # k dotýkajúcej sa istej inštancii. Len s merge_touching; od 26.10.2026 zapnuté (v2 podmienky).
    "merge_touching_rescue_low_conf": _MERGE_TOUCHING_RESCUE,
    # Podmienky záchrany: najviac takýto podiel plochy úlomku smie už ležať v kotve (inak je to
    # duplikát kotvy, nie chýbajúci kúsok; None = bez kontroly) a minimálna istota úlomku.
    "merge_touching_rescue_max_overlap": 0.5,
    "merge_touching_rescue_min_confidence": 0.08,

    # --- FP rejection ---
    "reject_background_blobs": _LARGE_BLOB,
    "reject_blob_min_bbox_image_fraction": 0.010,
    "reject_blob_min_mask_image_fraction": 0.015,
    "reject_blob_min_mask_fill_ratio": 0.68,
    "reject_blob_keep_confidence": 0.40,
    "reject_blob_classic_min_mask_image_fraction": 0.10,
    "reject_blob_large_mask_image_fraction": 0.025,
    "reject_blob_large_mask_max_confidence": 0.35,
    "reject_blob_large_mask_min_fill_ratio": 0.50,
    # Spatial gravel filter: OFF by default (too scene-specific; enable via dense profile or per-call)
    "reject_gravel_pebbles": False,
    "reject_gravel_max_cx_fraction": 0.17,
    "reject_gravel_max_cy_fraction": 0.30,
    "reject_gravel_max_area_px": 10000,
    "reject_gravel_min_fill_ratio": 0.58,
    "reject_gravel_max_confidence": 0.34,
    # Stricter pebble/speck cutoffs: rocks/gravel are not trash
    # (GT-mask eval: removes gravel FPs at negligible recall cost).
    # Large low-texture blobs (grass, asphalt, sky wrongly segmented as litter).
    # Measured over 20 annotated scenes: among instances covering >2.5% of the
    # frame, Canny edge density separates them cleanly — true litter p10 = 0.228,
    # false blobs p90 = 0.158. Area, fill ratio and colour std do NOT separate
    # (a genuine 8% litter patch exists), so the filter keys on texture only.
    "reject_flat_blobs": _LARGE_BLOB,
    "reject_flat_blob_min_area_fraction": 0.025,
    "reject_flat_blob_max_edge_density": 0.19,
    "reject_flat_blob_keep_confidence": 0.85,

    "reject_compact_pebbles": _SMALL_BLOB,
    "reject_compact_pebble_max_area_px": 10000,
    "reject_compact_pebble_min_fill_ratio": 0.60,
    "reject_compact_pebble_max_confidence": 0.32,
    "reject_low_conf_specks": _SMALL_BLOB,
    "reject_speck_max_area_px": 6000,
    "reject_speck_max_confidence": 0.15,

    # --- Device ---
    "device": "auto",
    "force_cpu": False,
    "class_filter": None,

    # --- Training ---
    "train_epochs": 90,
    "train_batch": 2,
    "train_image_size": 1280,
    "train_patience": 20,
    "train_workers": 2,
    "train_cache": "False",
    "train_amp": True,
    "train_optimizer": "auto",
    "train_lr0": 0.01,
    "train_weight_decay": 0.0005,
    "train_model_fallbacks": ["yolo26s-seg.pt"],

    # --- Visualization ---
    # Previews/overlays are for human viewing only (GUI panel, API base64,
    # thesis figures) — keep them small. Full-resolution previews of 12MP phone
    # photos produced 18-33 MB PNGs per artifact (~95 MB per analysis), which
    # stalled the Tkinter preview and the mobile app's base64 transfer.
    # The *mask* artifacts stay full-resolution: eval_cv scores IoU from them.
    "mask_alpha": 0.95,
    "preview_max_width": 1600,
    "preview_max_height": 1200,
    "overlay_artifact_max_side": 1600,
    "panel_title_height": 44,
    "colormap": cv2.COLORMAP_TURBO,

    # --- Profile ---
    "inference_profile": "default",
}

# Dense profile: lower conf thresholds, higher max_det, no spatial pebble filter
_DENSE_OVERRIDES: dict = {
    "max_det": 400,
    "confidence_threshold": 0.10,
    "predict_confidence_floor": 0.04,
    "micro_object_confidence_threshold": 0.04,
    "tiny_object_confidence_threshold": 0.10,
    "medium_object_confidence_threshold": 0.18,
    "reject_gravel_pebbles": False,
    "reject_compact_pebble_max_confidence": 0.20,
    "inference_profile": "dense",
}


def get_effective_config(profile: str | None = None) -> dict:
    """Return a config dict with the named profile applied on top."""
    cfg = dict(YOLO26_SEG_CONFIG)
    if profile is None:
        profile = str(cfg.get("inference_profile", "default"))
    if profile == "dense":
        cfg.update(_DENSE_OVERRIDES)
    return cfg
