"""Nájde predvolený detektor ohorky na cudzej ulici? (23.11.2026)

Súbor `lojony/cigarette-litter-street-photos` (HuggingFace, CC BY 4.0): 125 fotografií chodníka
vo Valencii z telefónu, 4000×1800, každý ohorok ručne ohraničený obdĺžnikom (`cigarette end`,
neisté `maybe`). Detektor tieto miesta nikdy nevidel, takže ide o test na novom meste.

Detektor beží presne ako v službe (dlaždice, postprocesing, filter plochy) cez runner `yolo26_seg`.
Ohorok sa počíta za nájdený, keď sa s jeho obdĺžnikom prekrýva obdĺžnik niektorej masky
(IoU ≥ 0,1 alebo stred masky leží v obdĺžniku ohorku). Ostatný odpad súbor neoznačuje, preto
„falošné“ nálezy sú len horný odhad.

    python tools/eval_external_butts.py
    python tools/eval_external_butts.py --weights weights/p4_mix_s0_best.pt --out results/exp_external_butts/p4mix
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))

DATA = _PROJEKT / "datasets" / "external" / "lojony_cig_street" / "frames"
SIZE_BINS = [(0, 1500, "< 1 500 px²"), (1500, 3000, "1 500–3 000 px²"), (3000, 6000, "3 000–6 000 px²"),
             (6000, 10 ** 9, "≥ 6 000 px²")]


def load_items(data: Path = DATA) -> list[dict]:
    items = []
    for split in ("train", "val", "test"):
        for line in (data / split / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            rec["path"] = str(data / split / rec["file_name"])
            rec["split"] = split
            items.append(rec)
    return items


def iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def matches(gt, pred) -> bool:
    cx, cy = pred[0] + pred[2] / 2, pred[1] + pred[3] / 2
    inside = gt[0] <= cx <= gt[0] + gt[2] and gt[1] <= cy <= gt[1] + gt[3]
    return inside or iou(gt, pred) >= 0.1


def detect(items: list[dict], cache: Path) -> dict:
    from method_scripts.yolo26_seg.config import get_effective_config
    from method_scripts.yolo26_seg.postprocess import InstancePostprocessor
    from method_scripts.yolo26_seg.viz import iter_instance_masks
    from runners import create_runner

    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["image_id"]] = rec
    todo = [it for it in items if it["image_id"] not in done]
    if not todo:
        return done
    runner = create_runner("yolo26_seg")
    model = runner._load_model()
    device = runner._resolve_device()
    class_ids = runner._resolve_class_ids(model)
    cfg = get_effective_config(runner.inference_profile)
    cache.parent.mkdir(parents=True, exist_ok=True)
    for n, it in enumerate(todo, 1):
        image = runner._read_color_image(Path(it["path"]))
        try:
            result = runner._run_predict(model, image, device, class_ids, cfg, InstancePostprocessor(cfg))[0]
            boxes = []
            for mask in iter_instance_masks(result, image.shape[:2]):
                ys, xs = np.nonzero(mask)
                if len(xs):
                    boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                                  int(ys.max() - ys.min() + 1), int(len(xs))])
        finally:
            gc.collect()
        rec = {"image_id": it["image_id"], "boxes": boxes}
        done[it["image_id"]] = rec
        with cache.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{n}/{len(todo)} {it['image_id']}: {len(boxes)} masiek, ohorkov {len(it['objects']['bbox'])}", flush=True)
    return done


def analyze(items: list[dict], det: dict) -> dict:
    found = defaultdict(lambda: [0, 0])          # kategória -> [nájdené, spolu]
    by_size = defaultdict(lambda: [0, 0])
    by_shot = defaultdict(lambda: [0, 0])
    by_light = defaultdict(lambda: [0, 0])
    preds_total = preds_unmatched = 0
    per_image = []
    for it in items:
        preds = [b[:4] for b in det[it["image_id"]]["boxes"]]
        gts = list(zip(it["objects"]["bbox"], it["objects"]["category"]))
        hit_pred = set()
        n_hit = 0
        for box, cat in gts:
            hit = [j for j, p in enumerate(preds) if matches(box, p)]
            hit_pred.update(hit)
            ok = bool(hit)
            found[cat][0] += ok
            found[cat][1] += 1
            if cat == "cigarette end":
                n_hit += ok
                area = box[2] * box[3]
                label = next(lbl for lo, hi, lbl in SIZE_BINS if lo <= area < hi)
                by_size[label][0] += ok
                by_size[label][1] += 1
                by_shot[it.get("shot_type", "?")][0] += ok
                by_shot[it.get("shot_type", "?")][1] += 1
                by_light[it.get("light", "?")][0] += ok
                by_light[it.get("light", "?")][1] += 1
        preds_total += len(preds)
        preds_unmatched += len(preds) - len(hit_pred)
        n_butts = sum(1 for _, c in gts if c == "cigarette end")
        per_image.append({"image_id": it["image_id"], "butts": n_butts, "found": n_hit, "preds": len(preds),
                          "unmatched_preds": len(preds) - len(hit_pred), "shot_type": it.get("shot_type")})
    images_with_butts = [p for p in per_image if p["butts"]]
    rate = lambda d: {k: {"found": v[0], "total": v[1], "recall": round(v[0] / v[1], 3) if v[1] else None}
                      for k, v in d.items()}
    return {
        "recall_by_category": rate(found),
        "recall_by_box_area": rate(by_size),
        "recall_by_shot_type": rate(by_shot),
        "recall_by_light": rate(by_light),
        "images": len(items),
        "images_with_butts": len(images_with_butts),
        "images_with_any_butt_found": sum(1 for p in images_with_butts if p["found"]),
        "predicted_masks": preds_total,
        "predicted_masks_not_on_butt_box": preds_unmatched,
        "per_image": per_image,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="iné váhy detektora (predvolene ako služba)")
    ap.add_argument("--out", default=str(_PROJEKT / "results" / "exp_external_butts" / "p16"))
    ap.add_argument("--data", default=str(DATA), help="priečinok frames/ súboru lojony")
    args = ap.parse_args()
    if args.weights:
        os.environ["YOLO26_SEG_WEIGHTS"] = str(Path(args.weights).resolve())
    out = Path(args.out)
    items = load_items(Path(args.data))
    det = detect(items, out / "detections.jsonl")
    summary = analyze(items, det)
    summary["weights"] = args.weights or "predvolené (služba)"
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for key in ("recall_by_category", "recall_by_box_area", "recall_by_shot_type", "recall_by_light"):
        print(key, json.dumps(summary[key], ensure_ascii=False))
    print("snímky s ohorkom:", summary["images_with_butts"], "s aspoň jedným nájdeným:",
          summary["images_with_any_butt_found"], "| masky:", summary["predicted_masks"],
          "mimo obdĺžnikov ohorkov:", summary["predicted_masks_not_on_butt_box"])


if __name__ == "__main__":
    main()
