"""Obrázky k P45: masky YOLO (nasadený postproces) proti zjednoteniu so SAM 3 (prompt boxu) a SAM 3 z textu.

Štyri panely na pár: snímka „pred“ s obrysom anotácie (zelená) | YOLO | YOLO ∪ SAM 3 box (modré = pixely,
ktoré pridal SAM 3) | SAM 3 z textu (oranžová). V titulku IoU s anotáciou.

    python tools/p45_render_sam3.py --pairs 2:10 0:32 3:67 2:14 4:26 --out results/p45/render \
        --segmenter sam3.pt --cache-dir results/p42_area/cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p45_rocks_heaps_cv import (FOLD_SEED, HEAP_FRAC, HEAP_TEXT, Segmenter, bbox, get_effective_config,  # noqa: E402
                                pairs_by_fold, postprocess, resize_to, sw)

GREEN, RED, BLUE, ORANGE = (60, 200, 60), (40, 40, 230), (230, 120, 30), (0, 150, 255)


def iou(m, gt):
    u = np.count_nonzero(m | gt)
    return np.count_nonzero(m & gt) / u if u else 0.0


def tint(img, mask, color, alpha=0.5):
    out = img.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def outline(img, mask, color, th):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, color, th)
    return img


def title(img, text):
    h = max(28, img.shape[0] // 18)
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 40, (20, 20, 20), max(1, h // 20),
                cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True, help="fold:pair_id")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segmenter", required=True)
    ap.add_argument("--weights-dir", type=Path, default=sw._PROJEKT / "weights")
    ap.add_argument("--dataset-root", type=Path, default=sw.DEFAULT_DATASET_ROOT)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--width", type=int, default=900)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sw.PREDICT_VARIANTS["deployed"] = {}
    by_fold = pairs_by_fold(args.dataset_root)
    seg = Segmenter(args.segmenter, args.device)
    frac = min(HEAP_FRAC)
    for spec in args.pairs:
        k, pid = spec.split(":", 1)
        k = int(k)
        pair = next(p for p in by_fold[k] if str(p["pair_id"]) == pid)
        w = args.weights_dir / f"p27_cv_fold{k}_p16full_s{FOLD_SEED[k]}_best.pt"
        image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        gt = sw.load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
        raw = sw.load_raw(sw._LazyModel(w), image, pid, "deployed", get_effective_config(None),
                          args.cache_dir / w.stem, args.device)
        inst = sw.instance_masks_at(postprocess(raw, image, {}), gt.shape)
        n_px = gt.size
        base = np.any(inst, axis=0) if len(inst) else np.zeros(gt.shape, bool)
        areas = inst.reshape(len(inst), -1).sum(1) if len(inst) else np.zeros(0)
        big = [j for j in range(len(inst)) if areas[j] >= frac * n_px]
        union = base.copy()
        for j, m in zip(big, seg.boxes(image, [list(bbox(inst[j])) for j in big])):
            if m is not None:
                union |= resize_to(m, gt.shape)
        text = [resize_to(m, gt.shape) for m in seg.text(image, HEAP_TEXT)]
        text = [m for m in text if m.sum() >= frac * n_px]
        tmask = np.any(np.array(text), axis=0) | base if text else base.copy()

        s = args.width / image.shape[1]
        sm = lambda m: cv2.resize(m.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
        img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        g, b, u, t = sm(gt), sm(base), sm(union), sm(tmask)
        th = max(2, args.width // 300)
        p1 = title(outline(img.copy(), g, GREEN, th), f"pair {pid} (fold {k}) - annotation")
        p2 = title(outline(tint(img, b, RED), g, GREEN, th), f"YOLO  IoU {iou(base, gt):.3f}")
        p3 = title(outline(tint(tint(img, b, RED), u & ~b, BLUE, 0.6), g, GREEN, th),
                   f"YOLO + SAM3 box  IoU {iou(union, gt):.3f}  (blue = added)")
        p4 = title(outline(tint(img, t, ORANGE), g, GREEN, th),
                   f"YOLO + SAM3 text  IoU {iou(tmask, gt):.3f}")
        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        f = args.out / f"sam3_pair{pid.replace('#', '_')}.jpg"
        cv2.imwrite(str(f), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{f.name}: base {iou(base, gt):.3f} union {iou(union, gt):.3f} text {iou(tmask, gt):.3f} "
              f"big {len(big)} text_masks {len(text)}", flush=True)


if __name__ == "__main__":
    main()
