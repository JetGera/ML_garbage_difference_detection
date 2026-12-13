from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent
# Dataset lives next to the projekt folder: AI/Dataset/!masks_for_training
DEFAULT_DATASET_ROOT = ROOT.parent / "Dataset" / "!masks_for_training"

try:
    from launcher.methods import METHODS
except ImportError:  # pragma: no cover - fallback for direct script execution
    from methods import METHODS  # type: ignore

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = IMAGE_SUFFIXES


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    pair_dir: Path
    before_path: Path
    after_path: Path
    ground_truth_mask_path: Path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _metric_value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _compute_segmentation_metrics(ground_truth_mask: np.ndarray, predicted_mask: np.ndarray) -> dict[str, float]:
    gt = ground_truth_mask > 0
    pred = predicted_mask > 0

    intersection = float(np.count_nonzero(gt & pred))
    gt_pixels = float(np.count_nonzero(gt))
    pred_pixels = float(np.count_nonzero(pred))
    union = float(np.count_nonzero(gt | pred))

    iou = intersection / union if union > 0 else 0.0
    dice = (2.0 * intersection) / (gt_pixels + pred_pixels) if (gt_pixels + pred_pixels) > 0 else 0.0

    return {
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "intersection_pixels": intersection,
        "union_pixels": union,
        "iou": float(iou),
        "dice": float(dice),
    }


def _compute_quantity_metrics(ground_truth: float, predicted: float) -> dict[str, float]:
    absolute_error = abs(float(ground_truth) - float(predicted))
    percentage_error = (absolute_error / abs(float(ground_truth)) * 100.0) if float(ground_truth) != 0.0 else 0.0
    return {
        "ground_truth": float(ground_truth),
        "predicted": float(predicted),
        "absolute_error": float(absolute_error),
        "mae": float(absolute_error),
        "mape": float(percentage_error),
        "percentage_error": float(percentage_error),
    }


def _extract_predicted_quantity_pixels(metrics: dict[str, Any], predicted_mask: np.ndarray | None) -> float | None:
    for key in (
        "change_pixels",
        "predicted_pixels",
        "mask_area_px",
        "semantic_change_pixels",
        "localized_change_pixels",
    ):
        value = metrics.get(key)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
    if predicted_mask is not None:
        return float(np.count_nonzero(predicted_mask > 0))
    return None


def _iter_pair_dirs(dataset_root: Path):
    if not dataset_root.exists():
        return []
    return [path for path in sorted(dataset_root.iterdir()) if path.is_dir()]


def _files_by_lower_name(path: Path) -> dict[str, Path]:
    """Mapa názov-v-malých-písmenách -> cesta. Základ vyhľadávania nezávislého od veľkosti písmen."""
    out: dict[str, Path] = {}
    for item in sorted(path.iterdir()):
        if item.is_file():
            out.setdefault(item.name.lower(), item)
    return out


def _find_image(path: Path, preferred_names: tuple[str, ...] = ()) -> Path | None:
    """Hľadá obrázok podľa zoznamu preferovaných názvov, IGNORUJE veľkosť písmen.

    Prečo je to kritické (zistené 7. septembra 2026 na klastri PERUN):
    predtým sa kontrolovalo `(path / "before.jpg").exists()`. Na Windows je súborový
    systém nerozlišujúci veľkosť písmen, takže "before.jpg" našlo súbor
    "before.JPG". Na Linuxe nie — kód padol do záložnej vetvy a vzal
    PRVÝ súbor adresára podľa abecedy, teda "after.JPG" namiesto "before.JPG".
    V našom súbore je 28 scén z 59 pomenovaných veľkými písmenami a na Linuxe
    vyhodnotenie porovnávalo masku „pred“ s predikciou na fotke „po“:
    IoU kleslo z 0.383 na 0.169 a 28 scén dávalo presne nulu.
    """
    files = _files_by_lower_name(path)
    # 1) presný názov zo zoznamu preferencií (bez ohľadu na veľkosť písmen)
    for name in preferred_names:
        candidate = files.get(name.lower())
        if candidate is not None and candidate.suffix.lower() in IMAGE_SUFFIXES:
            return candidate

    # 2) názov s číslom: "before 1.JPG", "after 2.JPG", "before_1.jpg".
    # Bez tejto vetvy scény 43/44/45 a «25 bad»/«25 easy» vracali TENTO ISTÝ súbor
    # ako before aj ako after (záložná vetva nižšie brala prvý súbor podľa abecedy —
    # "after 1.JPG"), a porovnanie snímky so sebou samou dávalo nuly vo všetkých signáloch.
    # Je to 5 scén z 52, teda 10 % vzorky s garantovane falošnou nulou.
    prefixes = []
    for name in preferred_names:
        stem = Path(name).stem.lower()
        if stem not in prefixes:
            prefixes.append(stem)
    for prefix in prefixes:
        numbered = sorted(
            item for lower, item in files.items()
            if item.suffix.lower() in IMAGE_SUFFIXES
            and (Path(lower).stem == prefix or Path(lower).stem.startswith(prefix + " ")
                 or Path(lower).stem.startswith(prefix + "_")
                 or Path(lower).stem.startswith(prefix + "-"))
        )
        if numbered:
            return numbered[0]

    # 3) posledná šanca: prvý vhodný súbor adresára
    image_files = [item for item in sorted(path.iterdir()) if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES]
    if not image_files:
        return None
    return image_files[0]


def _find_mask(path: Path) -> Path | None:
    preferred_names = (
        "mask_to_edit.png",
        "mask.png",
        "gt_mask.png",
        "ground_truth_mask.png",
        "label.png",
    )
    files = _files_by_lower_name(path)
    for name in preferred_names:
        candidate = files.get(name.lower())
        if candidate is not None:
            return candidate

    # Maska s číslom: "mask 1.png". Rovnaká chyba ako pri before/after.
    numbered_masks = sorted(
        item for lower, item in files.items()
        if item.suffix.lower() in MASK_SUFFIXES and Path(lower).stem.startswith("mask")
    )
    if numbered_masks:
        return numbered_masks[0]

    mask_candidates = [
        item
        for item in sorted(path.iterdir())
        if item.is_file()
        and item.suffix.lower() in MASK_SUFFIXES
        and "mask" in item.stem.lower()
    ]
    if mask_candidates:
        return mask_candidates[0]
    return None


def _numbered_by_prefix(pair_dir: Path, prefix: str, suffixes) -> dict[str, Path]:
    """{'1': <path>} pre súbory tvaru 'before 1.JPG', 'mask_2.png'. Bez čísla — preskočí."""
    out: dict[str, Path] = {}
    for item in sorted(pair_dir.iterdir()):
        if not item.is_file() or item.suffix.lower() not in suffixes:
            continue
        stem = item.stem.lower()
        if not stem.startswith(prefix):
            continue
        match = re.match(rf"^{re.escape(prefix)}[\s_\-]*(\d+)$", stem)
        if match:
            out.setdefault(match.group(1), item)
    return out


def _extra_pairs_from_folder(pair_dir: Path) -> list[tuple[str, Path, Path, Path]]:
    """Druhý a ďalšie označené páry v jednom priečinku-scéne.

    Priečinky 43, 44, 45 obsahujú po dva páry ('before 1' + 'mask 1', 'before 2' + 'mask 2'),
    a `_pair_from_folder` vracia práve jeden — druhý pár sa strácal. Tu sa berú
    iba páry od druhého; prvý zostáva starému kódu, aby sa jeho `pair_id`
    (a teda aj priradenie foldu podľa md5) nezmenil a predchádzajúce merania zostali
    porovnateľné.

    Vetva sa zapína iba ak je očíslovaných `before` viac než jeden — teda
    práve na 43/44/45. Scény s jedným `before` a nezhodným číslom `after`
    («25 easy»: before 2 + after 3) idú pôvodnou cestou bez zmien.
    """
    befores = _numbered_by_prefix(pair_dir, "before", IMAGE_SUFFIXES)
    if len(befores) < 2:
        return []
    afters = _numbered_by_prefix(pair_dir, "after", IMAGE_SUFFIXES)
    masks = _numbered_by_prefix(pair_dir, "mask", MASK_SUFFIXES)

    out: list[tuple[str, Path, Path, Path]] = []
    for num in sorted(befores, key=lambda value: int(value))[1:]:
        after = afters.get(num)
        mask = masks.get(num) or _find_mask(pair_dir)
        if after is None or mask is None:
            continue
        out.append((num, befores[num], after, mask))
    return out


def _pair_from_folder(pair_dir: Path) -> tuple[Path, Path, Path] | None:
    before = _find_image(pair_dir, ("before.png", "before.jpg", "before.jpeg", "AI_before.png", "AI_before.jpg"))
    after = _find_image(pair_dir, ("after.png", "after.jpg", "after.jpeg", "AI_after.png", "AI_after.jpg"))
    mask = _find_mask(pair_dir)

    if before is not None and after is not None and mask is not None:
        return before, after, mask

    before_dir = pair_dir / "before"
    after_dir = pair_dir / "after"
    if before_dir.exists() and after_dir.exists():
        before_candidates = [item for item in sorted(before_dir.iterdir()) if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES]
        for before_path in before_candidates:
            after_name_candidates = [
                before_path.name.replace("__before", "__after"),
                before_path.name.replace("_before", "_after"),
                before_path.name.replace("before", "after"),
            ]
            for after_name in dict.fromkeys(after_name_candidates):
                after_path = after_dir / after_name
                if after_path.exists():
                    mask = _find_mask(pair_dir)
                    if mask is not None:
                        return before_path, after_path, mask

    return None


def discover_pairs(dataset_root: Path = DEFAULT_DATASET_ROOT) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []
    skipped_pairs: list[dict[str, Any]] = []

    for pair_dir in _iter_pair_dirs(dataset_root):
        discovered = _pair_from_folder(pair_dir)
        if discovered is None:
            skipped_pairs.append({"pair_id": pair_dir.name, "reason": "no image files"})
            continue

        before_path, after_path, mask_path = discovered
        pairs.append(
            {
                "pair_id": pair_dir.name,
                "pair_dir": str(pair_dir),
                "before_path": str(before_path),
                "after_path": str(after_path),
                "ground_truth_mask_path": str(mask_path),
            }
        )

        for num, extra_before, extra_after, extra_mask in _extra_pairs_from_folder(pair_dir):
            if extra_before == before_path:
                continue
            pairs.append(
                {
                    "pair_id": f"{pair_dir.name}#{num}",
                    "pair_dir": str(pair_dir),
                    "before_path": str(extra_before),
                    "after_path": str(extra_after),
                    "ground_truth_mask_path": str(extra_mask),
                }
            )

    return pairs, skipped_pairs
