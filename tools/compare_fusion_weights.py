"""Porovnanie sád váh fúzie podľa vyváženej presnosti, nielen podľa AUC.

Prečo: `eval_hybrid search` vyberá váhy podľa AUC na 62 ťažkých negatívoch, ale rozhodnutie
systému sa robí prahom a výsledná metrika práce je vyvážená presnosť.
Tieto dve veci sa nemusia zhodovať: konfigurácia s lepším AUC môže dať horší verdikt
pri rovnakom prahu.

    python tools/compare_fusion_weights.py --cache results/eval_hybrid/signals.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from launcher.hybrid_fusion import FUSION_CONFIG, fuse  # noqa: E402

# Typy negatívov, podľa ktorých sa počíta špecificita (ako v tools/ablation.py).
NEG_KINDS = ("still_garbage", "paintover", "partial", "already_clean",
             "not_cleaned_real", "framed_out", "not_same_scene")

CANDIDATES = [
    ("aktuálna (0.3 / 0.5 / 0.2)", {"w_yolo_area": 0.3, "w_dirty": 0.5, "w_clip": 0.2}),
    ("výber pre p2_c6_s1 (0.4 / 0.0 / 0.6)", {"w_yolo_area": 0.4, "w_dirty": 0.0, "w_clip": 0.6}),
    ("výber pre predchádzajúce (0.3 / 0.1 / 0.6)", {"w_yolo_area": 0.3, "w_dirty": 0.1, "w_clip": 0.6}),
    ("kompromis (0.4 / 0.2 / 0.4)", {"w_yolo_area": 0.4, "w_dirty": 0.2, "w_clip": 0.4}),
    ("iba plocha (1.0 / 0.0 / 0.0)", {"w_yolo_area": 1.0, "w_dirty": 0.0, "w_clip": 0.0}),
    ("bez textu (0.5 / 0.5 / 0.0)", {"w_yolo_area": 0.5, "w_dirty": 0.5, "w_clip": 0.0}),
]


def score(pos, neg, weights) -> tuple[float, float, float]:
    cfg = dict(FUSION_CONFIG)
    cfg.update(weights)
    hit = [fuse(r["signals"], cfg).verdict == "cleaned" for r in pos]
    miss = [fuse(r["signals"], cfg).verdict == "cleaned" for r in neg]
    recall = sum(hit) / len(pos)
    spec = 1 - sum(miss) / len(neg)
    return recall, spec, (recall + spec) / 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()

    data = [r for r in json.loads(args.cache.read_text(encoding="utf-8"))
            if "signals" in r and "error" not in r]
    pos = [r for r in data if r.get("kind") == "cleaned"]
    neg = [r for r in data if r.get("kind") in NEG_KINDS]
    print("upratovaní: %d, negatívov: %d" % (len(pos), len(neg)))
    print()
    print("%-40s %9s %9s %11s" % ("váhy plocha/znečist./text", "recall", "špecif.", "vyváž."))
    print("-" * 72)
    rows = []
    for label, w in CANDIDATES:
        r, s, b = score(pos, neg, w)
        rows.append((b, label, r, s))
        print("%-40s %9.3f %9.3f %11.3f" % (label, r, s, b))
    print("-" * 72)
    best = max(rows)
    print("najlepšia podľa vyváženej presnosti: %s -> %.3f" % (best[1], best[0]))
    cur = next(x for x in rows if x[1].startswith("aktuálna"))
    print("aktuálna: %.3f | rozdiel: %+.3f" % (cur[0], best[0] - cur[0]))
    print()
    print("Ak má víťaz nulovú váhu znečistenia — EfficientNet sa dá odstrániť")
    print("z ostrého pipeline úplne, ušetrí to ~2.4 s na pár.")


if __name__ == "__main__":
    main()
