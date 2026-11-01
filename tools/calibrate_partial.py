"""Kalibrácia stupnice „čiastočne upratané“ na syntetických dvojiciach so známym podielom.

Problém (aplikacia/app_flow.md §7): pásmo „čiastočne upratané“ je dané iba prahmi skóre
(0,075 – 0,15) a nikto nevie, aký podiel odpadu mu zodpovedá — odstupňované príklady
v dátach nie sú. Tu sa vyrobia: na fotografiu „po“ anotovanej dvojice sa podľa ručnej
masky vráti časť odpadu z fotografie „pred“ (rovnaký postup ako podvrhy „čiastočné
upratanie“ v eval_hybrid.py), takže skutočný podiel odstráneného odpadu je známy
z plochy masky. Hybrid sa spustí na každej takej dvojici.

Cieľové podiely zostávajúceho odpadu: 0 (pôvodná fotografia „po“), 25, 50, 75, 100 %.
Komponenty masky sa vyberajú v náhodnom poradí (pevné semienko na scénu), kým zostávajúca
plocha nedosiahne cieľ; skutočný podiel sa zapíše.

Obmedzenie, ktoré treba uvádzať: osvetlenie, uhol a pozadie vloženého odpadu sú
z fotografie „pred“ a vkladá sa na rovnaké súradnice — skutočné čiastočné upratanie
vyzerá inak. Kalibrácia je preto optimistická a treba ju overiť na reálnych fotkách.

    python tools/calibrate_partial.py            # extrakcia (inkrementálne) + vyhodnotenie
    python tools/calibrate_partial.py --report   # len vyhodnotenie z uloženého JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))
sys.path.insert(0, str(_PROJEKT / "tools"))

from extract_method_metrics import discover_pairs  # noqa: E402
from hybrid_population import load_derived  # noqa: E402

OUT_DIR = _PROJEKT / "results" / "calibration"
IMG_DIR = OUT_DIR / "images"
TARGETS = (0.0, 0.25, 0.5, 0.75, 1.0)   # podiel ZOSTÁVAJÚCEHO odpadu


def _weights_name() -> str:
    from launcher.method_scripts.yolo26_seg.config import YOLO26_SEG_CONFIG
    return Path(str(YOLO26_SEG_CONFIG["weights_path"])).stem


def _composite(pair: dict, target_remaining: float, out_path: Path) -> float | None:
    """Vytvorí fotografiu „po“ s vráteným podielom odpadu; vráti skutočný podiel ODSTRÁNENÉHO."""
    after = cv2.imread(pair["after_path"])
    if target_remaining == 0.0:
        return 1.0 if after is not None else None
    before = cv2.imread(pair["before_path"])
    mask = cv2.imread(pair["ground_truth_mask_path"], cv2.IMREAD_GRAYSCALE)
    if before is None or after is None or mask is None:
        return None
    h, w = after.shape[:2]
    before_r = cv2.resize(before, (w, h))
    litter = cv2.resize((mask > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    total = int(litter.sum())
    if total < 50:
        return None
    n, labels = cv2.connectedComponents(litter)
    comps = [(i, int((labels == i).sum())) for i in range(1, n)]
    seed = int(hashlib.md5(pair["pair_id"].encode()).hexdigest()[:8], 16)
    random.Random(seed).shuffle(comps)
    keep, area = [], 0
    for i, a in comps:
        if area >= target_remaining * total:
            break
        keep.append(i)
        area += a
    pasted = np.isin(labels, keep)
    comp = after.copy()
    comp[pasted] = before_r[pasted]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), comp)
    return 1.0 - area / total


def extract() -> Path:
    from launcher.runners import create_runner

    weights = _weights_name()
    out_json = OUT_DIR / f"partial_{weights}.json"
    done = {}
    if out_json.exists():
        for r in json.loads(out_json.read_text(encoding="utf-8")):
            done[(r["pair"], r["target"])] = r

    derived = load_derived()
    generated = {k.removeprefix("clean_") for k, v in derived.items() if v.get("generated")}
    pairs = [p for p in discover_pairs()[0] if p["pair_id"] not in generated]

    runner = create_runner("hybrid")
    records = list(done.values())
    total = len(pairs) * len(TARGETS)
    k = 0
    for pair in pairs:
        for target in TARGETS:
            k += 1
            if (pair["pair_id"], target) in done:
                continue
            safe = pair["pair_id"].replace(" ", "_").replace("#", "-")
            after_path = Path(pair["after_path"]) if target == 0.0 else IMG_DIR / f"{safe}_r{int(target * 100)}.png"
            removed = _composite(pair, target, after_path)
            if removed is None:
                continue
            t0 = time.time()
            try:
                res = runner.analyze(pair["before_path"], str(after_path))
                m = res.metrics
                rec = {"pair": pair["pair_id"], "target": target, "removed": round(removed, 4),
                       "score": float(m.get("cleanup_score", 0.0)), "verdict": m.get("hybrid_verdict"),
                       "area_removal": m.get("sig_yolo_area_removal"), "seconds": round(time.time() - t0, 1)}
            except Exception as exc:  # noqa: BLE001
                rec = {"pair": pair["pair_id"], "target": target, "removed": round(removed, 4), "error": str(exc)}
            records.append(rec)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{k}/{total}] {pair['pair_id']} r={target} removed={removed:.2f} "
                  f"-> {rec.get('verdict')} s={rec.get('score', float('nan')):.3f}", flush=True)
    return out_json


def report(path: Path) -> dict:
    from sklearn.isotonic import IsotonicRegression

    data = [r for r in json.loads(path.read_text(encoding="utf-8")) if "score" in r]
    scenes = sorted({r["pair"].split("#")[0].split(" ")[0] for r in data})

    # Leave-one-scene-out: izotonická regresia skóre → podiel odstráneného, chyba na nevidenej scéne.
    errors = []
    for scene in scenes:
        train = [r for r in data if r["pair"].split("#")[0].split(" ")[0] != scene]
        test = [r for r in data if r["pair"].split("#")[0].split(" ")[0] == scene]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso.fit([r["score"] for r in train], [r["removed"] for r in train])
        errors += [abs(iso.predict([r["score"]])[0] - r["removed"]) for r in test]

    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit([r["score"] for r in data], [r["removed"] for r in data])

    bins = [(0.0, 0.125), (0.125, 0.375), (0.375, 0.625), (0.625, 0.875), (0.875, 1.01)]
    table = []
    for lo, hi in bins:
        rows = [r for r in data if lo <= r["removed"] < hi]
        if not rows:
            continue
        counts = {v: sum(1 for r in rows if r["verdict"] == v) for v in ("cleaned", "partially_cleaned", "not_cleaned")}
        table.append({"removed_from": lo, "removed_to": min(hi, 1.0), "n": len(rows),
                      "median_score": round(float(np.median([r["score"] for r in rows])), 3), **counts})

    grid = np.linspace(0, 1, 201)
    pred = iso.predict(grid)

    def score_for(fraction):
        hit = grid[pred >= fraction]
        return round(float(hit[0]), 3) if hit.size else None

    from scipy import stats
    rho = stats.spearmanr([r["score"] for r in data], [r["removed"] for r in data])
    summary = {
        "file": path.name, "n": len(data), "scenes": len(scenes),
        "spearman_score_vs_removed": round(float(rho.statistic), 3),
        "loso_mae_removed_fraction": round(float(np.mean(errors)), 3),
        "score_for_removed": {f: score_for(f) for f in (0.25, 0.5, 0.75)},
        "bins": table,
    }
    (path.with_name(path.stem + "_report.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    target = OUT_DIR / f"partial_{_weights_name()}.json"
    if not args.report:
        target = extract()
    report(target)
