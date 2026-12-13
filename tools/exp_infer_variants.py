"""Zmeny inferencie bez pretrénovania v krížovej validácii po scénach (10.12.2026).

Každú z 55 dvojíc segmentuje model zo skupiny, ktorá jej scénu nevidela (váhy P27, rovnaké ako
`results/cv/scene_cv_p16_p33.json`, IoU 0,611). Varianty na fotografii pred upratovaním:

    base   konfigurácia služby (kontrola: má vyjsť ≈ 0,611)
    zoom   dlaždice 640 px zväčšené na 1 280 px (2× zoom), aj na malých fotografiách
    small  base + iba malé inštancie zo zoom (plocha < SMALL_AREA_REF px pri 1 024 px strane)
    sam    base, masky inštancií nahradené maskou SAM 2 z ich obdĺžnika (--sam)

Okrem pixelového IoU sa počíta úplnosť drobných objektov: súvislé oblasti ručnej masky menšie ako
0,05 % záberu, nájdené pri pokrytí aspoň 30 %.

    python tools/exp_infer_variants.py
    python tools/exp_infer_variants.py --sam weights/third_party/sam2/sam2.1_b.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

from extract_method_metrics import DEFAULT_DATASET_ROOT, discover_pairs  # noqa: E402

FOLDS = _PROJEKT / "results" / "cv" / "folds.json"
WEIGHTS = {0: "p27_cv_fold0_p16full_s1_best.pt", 1: "p27_cv_fold1_p16full_s2_best.pt",
           2: "p27_cv_fold2_p16full_s0_best.pt", 3: "p27_cv_fold3_p16full_s0_best.pt",
           4: "p27_cv_fold4_p16full_s0_best.pt"}
WEIGHTS_DIR = _PROJEKT / "weights" / "cluster_all"
OUT = _PROJEKT / "results" / "exp_infer_variants"
SMALL_AREA_REF = 850          # px pri strane 1 024 (= medium_object_area_px služby)
TINY_FRACTION = 0.0005        # drobný objekt ručnej masky: < 0,05 % záberu


def fold_of_folder() -> dict[str, int]:
    data = json.loads(FOLDS.read_text(encoding="utf-8"))
    return {folder: f["fold"] for f in data["folds"] for folder in f["folders"]}


def pixel_iou(gt: np.ndarray, pred: np.ndarray) -> dict:
    inter = float(np.count_nonzero(gt & pred))
    g, p = float(np.count_nonzero(gt)), float(np.count_nonzero(pred))
    union = g + p - inter
    return {"iou": inter / union if union else 0.0, "precision": inter / p if p else 0.0,
            "recall": inter / g if g else 0.0}


def tiny_recall(gt: np.ndarray, pred: np.ndarray) -> tuple[int, int]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    limit = TINY_FRACTION * gt.size
    found = total = 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= limit or area < 4:
            continue
        total += 1
        comp = labels == i
        found += np.count_nonzero(comp & pred) >= 0.3 * area
    return int(found), int(total)


class Detector:
    def __init__(self):
        from method_scripts.yolo26_seg.config import get_effective_config
        from method_scripts.yolo26_seg.postprocess import InstancePostprocessor
        from method_scripts.yolo26_seg.viz import iter_instance_masks
        from runners import create_runner
        self.iter_masks = iter_instance_masks
        self.Post = InstancePostprocessor
        self.runner = create_runner("yolo26_seg")
        self.base_cfg = get_effective_config(self.runner.inference_profile)
        self.zoom_cfg = dict(self.base_cfg, tile_size=640, tile_inference_mode="always")

    def set_weights(self, path: Path):
        self.runner.weights_path = path

    def instances(self, image: np.ndarray, cfg: dict) -> list[tuple[np.ndarray, list[int]]]:
        model = self.runner._load_model()
        device = self.runner._resolve_device()
        ids = self.runner._resolve_class_ids(model)
        result = self.runner._run_predict(model, image, device, ids, cfg, self.Post(cfg))[0]
        out = []
        for m in self.iter_masks(result, image.shape[:2]):
            m = m.reshape(image.shape[:2]) if m.ndim == 3 else m
            ys, xs = np.nonzero(m)
            if len(xs):
                out.append((m, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))
        return out


def union(instances, shape) -> np.ndarray:
    acc = np.zeros(shape[:2], dtype=bool)
    for m, _ in instances:
        acc |= np.asarray(m, dtype=bool).reshape(shape[:2])
    return acc


def sam_refine(sam, image: np.ndarray, instances) -> list[tuple[np.ndarray, list[int]]]:
    if not instances:
        return []
    boxes = [b for _, b in instances]
    res = sam(image, bboxes=boxes, verbose=False)[0]
    out = []
    data = res.masks.data.cpu().numpy() if res.masks is not None else []
    for (orig, box), sm in zip(instances, data):
        sm = sm > 0.5
        if sm.shape != orig.shape:
            sm = cv2.resize(sm.astype(np.uint8), (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        inter = np.count_nonzero(sm & orig)
        uni = np.count_nonzero(sm | orig)
        # SAM môže pri neistom obdĺžniku vybrať celé pozadie; vtedy ponechať pôvodnú masku.
        out.append((sm if uni and inter / uni >= 0.3 else orig, box))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam", default=None, help="váhy SAM 2 (Ultralytics), zapne variant sam")
    ap.add_argument("--variants", default="base,zoom,small")
    ap.add_argument("--max-pairs", type=int, default=None)
    args = ap.parse_args()
    variants = args.variants.split(",") + (["sam"] if args.sam else [])
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "per_pair.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["pair_id"]] = rec

    folds = fold_of_folder()
    pairs, _ = discover_pairs(DEFAULT_DATASET_ROOT)
    pairs = sorted(pairs, key=lambda p: folds.get(str(p["pair_id"]).split("#")[0], 9))
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    det = Detector()
    sam = None
    if args.sam:
        from ultralytics import SAM
        sam = SAM(args.sam)
    for n, pair in enumerate(pairs, 1):
        pid = str(pair["pair_id"])
        rec = done.get(pid, {"pair_id": pid})
        todo = [v for v in variants if v not in rec]
        if not todo:
            continue
        fold = folds[pid.split("#")[0]]
        det.set_weights(WEIGHTS_DIR / WEIGHTS[fold])
        image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(pair["ground_truth_mask_path"]), cv2.IMREAD_GRAYSCALE)
        if gt.shape[:2] != image.shape[:2]:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = (gt > 0).reshape(image.shape[:2])
        rec["fold"], rec["side"] = fold, int(max(image.shape[:2]))
        base = det.instances(image, det.base_cfg)
        preds = {"base": union(base, gt.shape)}
        if "zoom" in todo or "small" in todo:
            zoom = det.instances(image, det.zoom_cfg)
            preds["zoom"] = union(zoom, gt.shape)
            scale = (max(image.shape[:2]) / 1024.0) ** 2
            small = [(m, b) for m, b in zoom if np.count_nonzero(m) < SMALL_AREA_REF * scale]
            preds["small"] = preds["base"] | union(small, gt.shape)
        if "sam" in todo:
            preds["sam"] = union(sam_refine(sam, image, base), gt.shape)
        for v in todo:
            m = pixel_iou(gt, preds[v])
            f, t = tiny_recall(gt, preds[v])
            rec[v] = {k: round(x, 4) for k, x in m.items()} | {"tiny_found": f, "tiny_total": t}
        with cache.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        done[pid] = rec
        print(f"{n}/{len(pairs)} {pid} fold {fold} " + " ".join(f"{v}={rec[v]['iou']:.3f}" for v in variants if v in rec), flush=True)
        del preds, base
        gc.collect()

    summary = {}
    recs = [done[str(p["pair_id"])] for p in pairs if str(p["pair_id"]) in done]
    for v in variants:
        rows = [r for r in recs if v in r]
        if not rows:
            continue
        summary[v] = {
            "n": len(rows),
            "iou": round(statistics.fmean(r[v]["iou"] for r in rows), 4),
            "iou_big": round(statistics.fmean([r[v]["iou"] for r in rows if r["side"] >= 1600] or [0]), 4),
            "iou_small": round(statistics.fmean([r[v]["iou"] for r in rows if r["side"] < 1600] or [0]), 4),
            "precision": round(statistics.fmean(r[v]["precision"] for r in rows), 4),
            "recall": round(statistics.fmean(r[v]["recall"] for r in rows), 4),
            "tiny_recall": round(sum(r[v]["tiny_found"] for r in rows) / max(1, sum(r[v]["tiny_total"] for r in rows)), 4),
            "tiny_total": sum(r[v]["tiny_total"] for r in rows),
        }
        if v != "base":
            from scipy.stats import wilcoxon
            paired = [(r["base"]["iou"], r[v]["iou"]) for r in rows if "base" in r]
            diffs = [b - a for a, b in paired]
            summary[v]["delta_vs_base"] = round(statistics.fmean(diffs), 4)
            summary[v]["better_worse"] = [sum(d > 0.001 for d in diffs), sum(d < -0.001 for d in diffs)]
            if any(abs(d) > 0 for d in diffs):
                summary[v]["wilcoxon_p"] = round(float(wilcoxon(diffs).pvalue), 4)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
