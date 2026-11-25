"""P50: ansámbel sidov p16_full v krížovej validácii po scénach (len nevidené páry).

Každý model foldu prejde nasadeným reťazcom (surová inferencia z keše P42 / dopočítaná, nasadený
postproces); výsledné masky (zjednotenie inštancií) sa skombinujú po pixeloch:
  vote   — pixel je odpad, ak ho má väčšina modelov (>= n//2 + 1; pri 2 modeloch = prienik)
  all    — prienik všetkých
  any    — zjednotenie všetkých
Zrútené behy (najlepšia epocha <= 15) sa do ansámblu nedávajú — zoznam sidov je argumentom.

    python tools/p50_seed_ensemble_cv.py --out results/p50 --seeds 0=1,2,3 1=2,6,7 2=0,1,2 3=0,1,2 4=0,2,3
    python tools/p50_seed_ensemble_cv.py --summarize --out results/p50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_area_filters_cv as p42  # noqa: E402
from p45_rocks_heaps_cv import pairs_by_fold, postprocess  # noqa: E402

sw = p42.sw
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402

import cv2  # noqa: E402

REF_SEED = p42.FOLD_SEED  # model foldu v P33 (referencia 0.611)


def iou(pred, gt):
    i = np.count_nonzero(pred & gt)
    u = np.count_nonzero(pred | gt)
    return i / u if u else 0.0


def run(args):
    by_fold = pairs_by_fold(args.dataset_root)
    sw.PREDICT_VARIANTS["deployed"] = {}
    for spec in args.seeds:
        k, seeds = spec.split("=")
        k = int(k)
        # číslo = sid p27_cv_fold{k}_p16full_s{N}; iné = meno váh (napr. p51_cv_fold1_fp32_s0)
        seeds = [int(s) if s.isdigit() else s for s in seeds.split(",")]
        models = {}
        for s in seeds:
            stem = f"p27_cv_fold{k}_p16full_s{s}" if isinstance(s, int) else s
            w = args.weights_dir / f"{stem}_best.pt"
            models[s] = (sw._LazyModel(w), (args.cache_dir or args.out / "cache") / w.stem)
        print(f"===== fold {k}: sidy {seeds}, {len(by_fold[k])} párov", flush=True)
        per_pair = {}
        for pair in by_fold[k]:
            pid = str(pair["pair_id"])
            image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
            gt = sw.load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
            masks = {}
            for s, (model, cache) in models.items():
                raw = sw.load_raw(model, image, pid, "deployed", get_effective_config(None), cache, args.device)
                inst = sw.instance_masks_at(postprocess(raw, image, {}), gt.shape)
                masks[s] = np.any(inst, axis=0) if len(inst) else np.zeros(gt.shape, bool)
            stack = np.stack(list(masks.values()))
            n = len(stack)
            row = {f"s{s}": iou(m, gt) for s, m in masks.items()}
            row["vote"] = iou(stack.sum(0) >= n // 2 + 1, gt)  # väčšina; pri 2 modeloch prienik
            row["all"] = iou(stack.all(0), gt)
            row["any"] = iou(stack.any(0), gt)
            per_pair[pid] = row
            print(f"  {pid:>12} " + " ".join(f"{a} {b:.3f}" for a, b in row.items()), flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"fold{k}.json").write_text(json.dumps({"fold": k, "seeds": seeds, "per_pair": per_pair}),
                                                encoding="utf-8")


def summarize(args):
    from scipy.stats import wilcoxon
    rows = []
    for k in range(5):
        f = args.out / f"fold{k}.json"
        if not f.exists():
            print(f"chýba fold {k}")
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        ref = f"s{REF_SEED[k]}"
        for pid, r in d["per_pair"].items():
            singles = [v for a, v in r.items() if a.startswith("s")]
            rows.append({"fold": k, "pid": pid, "ref": r[ref], "mean_single": float(np.mean(singles)),
                         "vote": r["vote"], "all": r["all"], "any": r["any"]})
    print(f"párov {len(rows)}")
    for v in ("ref", "mean_single", "vote", "all", "any"):
        x = np.array([r[v] for r in rows])
        line = f"{v:<12} IoU {x.mean():.4f}"
        if v != "ref":
            d = x - np.array([r["ref"] for r in rows])
            p = wilcoxon(d, zero_method="zsplit").pvalue if np.any(d) else 1.0
            pf = [round(float(np.mean([r[v] - r["ref"] for r in rows if r["fold"] == k])), 3) for k in range(5)]
            line += f"  Δ proti referencii {d.mean():+.4f}  {int((d > 1e-4).sum())}/{int((d < -1e-4).sum())}  p {p:.3f}  po foldoch {pf}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="*", default=[])
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--weights-dir", type=Path, default=sw._PROJEKT / "weights")
    ap.add_argument("--dataset-root", type=Path, default=sw.DEFAULT_DATASET_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    summarize(args) if args.summarize else run(args)


if __name__ == "__main__":
    main()
