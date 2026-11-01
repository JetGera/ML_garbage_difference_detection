"""Evaluate the yolo26_seg pipeline against ground-truth masks on example folders.

Runs the exact production pipeline (run_predict + InstancePostprocessor) for one
or more weight files and compares combined predicted masks with GT masks from
AI/Dataset/!masks_for_training/<folder>/.

Metrics per image:
  - pixel precision / recall / IoU / F1
  - GT instance recall (connected components of GT hit by prediction)
  - predicted-instance FP count (instances with almost no GT overlap)

Also saves diagnostic overlays: GT contours (green), predicted TP pixels (blue),
missed GT pixels (yellow), FP predicted pixels (red).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT / "launcher"))

from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.inference import run_predict  # noqa: E402
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    raise SystemExit("ultralytics not installed") from exc

DATASET_ROOT = Path(r"C:\Coding\DP\AI\Dataset\!masks_for_training")
DEFAULT_FOLDERS = ["1", "3", "4", "10", "25 easy"]
MASK_HINTS = ("mask", "masks", "mask_to_edit")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _find_before_and_mask(folder: Path) -> tuple[Path, Path, Path | None]:
    images = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    befores = sorted(p for p in images if p.stem.lower().startswith("before"))
    afters = sorted(p for p in images if "after" in p.stem.lower())
    masks = sorted(
        (p for p in images if any(h in p.stem.lower() for h in MASK_HINTS)),
        key=lambda p: (0 if p.stem.lower() in {"mask", "masks"} else 1, p.name.lower()),
    )
    if not befores or not masks:
        raise FileNotFoundError(f"before/mask not found in {folder}")
    return befores[0], masks[0], afters[0] if afters else None


def _load_gt(mask_path: Path, image_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"failed to read mask {mask_path}")
    if mask.ndim == 3:  # ultralytics patches cv2.imread to always return 3 dims
        mask = mask[..., 0]
    h, w = image_shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _gt_components(gt: np.ndarray, min_area: int = 50) -> list[np.ndarray]:
    n, labels = cv2.connectedComponents(gt.astype(np.uint8))
    comps = []
    for i in range(1, n):
        comp = labels == i
        if int(comp.sum()) >= min_area:
            comps.append(comp)
    return comps


def evaluate_one(
    model, image_path: Path, mask_path: Path, cfg: dict, post: InstancePostprocessor, device: str
) -> tuple[dict, np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image {image_path}")
    gt = _load_gt(mask_path, image.shape[:2])

    raw, elapsed_ms, tile_count = run_predict(model, image, device, None, cfg)
    result = post.run(raw, image.shape[:2])

    inst_masks = result.masks.data  # [N, H, W] bool
    confs = result.boxes.conf
    pred = np.any(inst_masks, axis=0) if inst_masks.shape[0] else np.zeros(image.shape[:2], bool)

    inter = int(np.logical_and(pred, gt).sum())
    p_area = int(pred.sum())
    g_area = int(gt.sum())
    union = p_area + g_area - inter
    precision = inter / p_area if p_area else 0.0
    recall = inter / g_area if g_area else 0.0
    iou = inter / union if union else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    comps = _gt_components(gt)
    hit = sum(1 for c in comps if np.logical_and(c, pred).sum() / c.sum() >= 0.30)
    partial = sum(
        1 for c in comps if 0.0 < np.logical_and(c, pred).sum() / c.sum() < 0.30
    )

    fp_instances = 0
    fp_mask = np.zeros(image.shape[:2], bool)
    for i in range(inst_masks.shape[0]):
        m = inst_masks[i]
        a = int(m.sum())
        if a == 0:
            continue
        overlap = np.logical_and(m, gt).sum() / a
        if overlap < 0.10:
            fp_instances += 1
            fp_mask |= m

    metrics = {
        "image": image_path.name,
        "pixels_gt": g_area,
        "pixels_pred": p_area,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "iou": round(iou, 4),
        "f1": round(f1, 4),
        "gt_instances": len(comps),
        "gt_hit": hit,
        "gt_partial": partial,
        "gt_missed": len(comps) - hit - partial,
        "pred_instances": int(inst_masks.shape[0]),
        "fp_instances": fp_instances,
        "mean_conf": round(float(confs.mean()), 4) if confs.size else 0.0,
        "inference_ms": round(elapsed_ms, 1),
        "tiles": tile_count,
    }

    # Diagnostic overlay
    overlay = image.copy()
    tp = np.logical_and(pred, gt)
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(pred, ~gt)
    color = np.zeros_like(image)
    color[tp] = (255, 120, 0)    # blue-ish: correct
    color[fn] = (0, 220, 255)    # yellow: missed GT
    color[fp] = (0, 0, 255)      # red: false positive px
    blend_zone = tp | fn | fp
    overlay[blend_zone] = cv2.addWeighted(image, 0.35, color, 0.65, 0)[blend_zone]
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    return metrics, overlay


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        nargs="+",
        required=True,
        help="One or more label=path entries, e.g. taco=C:/w/taco.pt",
    )
    parser.add_argument("--folders", nargs="+", default=DEFAULT_FOLDERS)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--out-dir", type=Path, default=_PROJEKT / "results" / "eval_yolo26")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="Config overrides as key=value (value parsed as Python literal when possible).",
    )
    args = parser.parse_args()

    cfg = get_effective_config(args.profile)
    import ast

    for item in args.set:
        key, _, value = item.partition("=")
        try:
            cfg[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            cfg[key] = value
    post = InstancePostprocessor(cfg)

    all_results: dict[str, list[dict]] = {}
    for entry in args.weights:
        label, _, path = entry.partition("=")
        weight_path = Path(path)
        if not weight_path.exists():
            print(f"[skip] {label}: {weight_path} not found")
            continue
        print(f"\n=== {label}: {weight_path} ===")
        model = YOLO(str(weight_path))
        out_dir = args.out_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for folder_name in args.folders:
            folder = DATASET_ROOT / folder_name
            before, mask, _after = _find_before_and_mask(folder)
            m, overlay = evaluate_one(model, before, mask, cfg, post, args.device)
            m["folder"] = folder_name
            rows.append(m)
            cv2.imwrite(str(out_dir / f"{folder_name.replace(' ', '_')}.jpg"), overlay)
            print(
                f"  {folder_name:>8}: IoU={m['iou']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
                f"| GT inst {m['gt_hit']}+{m['gt_partial']}~ / {m['gt_instances']} "
                f"| FP inst {m['fp_instances']}/{m['pred_instances']} | {m['inference_ms']:.0f}ms {m['tiles']}t"
            )

        mean_iou = float(np.mean([r["iou"] for r in rows]))
        tot_gt = sum(r["gt_instances"] for r in rows)
        tot_hit = sum(r["gt_hit"] for r in rows)
        tot_fp = sum(r["fp_instances"] for r in rows)
        tot_pred = sum(r["pred_instances"] for r in rows)
        print(
            f"  ---- mean IoU={mean_iou:.3f} | GT inst hit {tot_hit}/{tot_gt} "
            f"| FP inst {tot_fp}/{tot_pred}"
        )
        all_results[label] = rows

    (args.out_dir / "metrics.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    print(f"\nSaved metrics + overlays to {args.out_dir}")


if __name__ == "__main__":
    main()
