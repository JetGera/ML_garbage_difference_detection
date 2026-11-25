"""P42: plošné filtre postprocesu na modeloch krížovej validácie po scénach (P27, len nevidené páry).

Nasadený postproces škáluje všetky plošné prahy faktorom (dlhá strana / 1024)^2, na 4032 px ×15.5.
Malé nálezy v praxi neodstraňuje `min_mask_area_px` (~850 px), ale dva filtre s plošným stropom:
  „smietka“:   plocha <= 6000·s  a conf < 0.15             (~93 000 px na 12 MP)
  „kamienok“:  plocha <= 10000·s, conf < 0.32, výplň >= 0.6 (~155 000 px)
Varianty ich vypínajú, obmedzujú na pevnú fyzickú veľkosť alebo menia prah istoty.
Navyše sa počíta záchyt malých objektov GT (komponent < 2000 px, zásah = pokrytie >= 30 %).

    python tools/sweep_area_filters_cv.py --out results/p42_area --folds 0 1 2 3 4 \
        [--dataset-root ...] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO26_HUGE_FILTER", "0")
os.environ.setdefault("YOLO26_LARGE_BLOB_FILTERS", "0")
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "tools"))
import numpy as np  # noqa: E402
import sweep_yolo26_postprocess as sw  # noqa: E402

SMALL_PX = 2000
# Sid modelu foldu ako v P33 (p27f{k}_new): folds 0 a 1 so sidom 0 sa zrútili a opakovali sa.
FOLD_SEED = {0: 1, 1: 2, 2: 0, 3: 0, 4: 0}

LOOSE = {"min_mask_area_px": 7, "micro_object_area_px": 13}
VARIANTS = {
    "base": ("deployed", {}),
    "min7": ("deployed", dict(LOOSE)),
    "speck_off": ("deployed", {**LOOSE, "reject_low_conf_specks": False}),
    "pebble_off": ("deployed", {**LOOSE, "reject_compact_pebbles": False}),
    "both_off": ("deployed", {**LOOSE, "reject_low_conf_specks": False, "reject_compact_pebbles": False}),
    # fyzický strop: smietky <= ~6 cm2, kamienky <= ~10 cm2 (namiesto ~45 / ~75 cm2)
    "phys_cap": ("deployed", {**LOOSE, "reject_speck_max_area_px": 800, "reject_compact_pebble_max_area_px": 1300}),
    "speck_c08": ("deployed", {**LOOSE, "reject_speck_max_confidence": 0.08}),
    "pebble_c20": ("deployed", {**LOOSE, "reject_compact_pebble_max_confidence": 0.20}),
}

_score = sw.score


def score(inst, gt, comps):
    r = _score(inst, gt, comps)
    pred = np.any(inst, axis=0) if inst.shape[0] else np.zeros(gt.shape, bool)
    small = [(y, x, c) for y, x, c in comps if np.count_nonzero(c) < SMALL_PX]
    hits = 0
    for y, x, c in small:
        w = pred[y:y + c.shape[0], x:x + c.shape[1]]
        hits += np.count_nonzero(w & c) / np.count_nonzero(c) >= 0.30
    r["small_obj"], r["small_hit30"] = len(small), int(hits)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--weights-dir", type=Path, default=PROJ / "weights")
    ap.add_argument("--dataset-root", type=Path, default=sw.DEFAULT_DATASET_ROOT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sw.PREDICT_VARIANTS["deployed"] = {}
    sw.VARIANTS.clear()
    sw.VARIANTS.update(VARIANTS)
    sw.score = score

    folds = json.load(open(PROJ / "results/cv/folds.json", encoding="utf-8"))["folds"]
    pairs, _ = sw.discover_pairs(args.dataset_root)
    for k in args.folds:
        held = set(folds[k]["folders"])
        ids = [str(p["pair_id"]) for p in pairs if str(p["pair_id"]).split("#")[0] in held]
        print(f"===== fold {k}: {len(ids)} párov", flush=True)
        sys.argv = ["sweep", "--weights", str(args.weights_dir / f"p27_cv_fold{k}_p16full_s{FOLD_SEED[k]}_best.pt"),
                    "--dataset-root", str(args.dataset_root), "--device", args.device,
                    "--pairs", *ids, "--variants", *VARIANTS, "--out-dir", str(args.out),
                    "--cache-dir", str(args.out / "cache"), "--out-name", f"fold{k}.json"]
        sw.main()


if __name__ == "__main__":
    main()
