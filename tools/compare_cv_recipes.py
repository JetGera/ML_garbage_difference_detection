"""Porovnanie dvoch receptov na NEVIDENÝCH scénach: párovo, pár po páre.

Zmrazenie (P22) porovnávalo recepty na scénach, ktoré detektor videl. Tu sa berú výstupy
krížovej validácie po scénach (`tools/eval_scene_cv.py`, pole `per_pair`: [IoU nevidené,
IoU hotového modelu, fold]) pre dva recepty na tých istých foldoch a porovná sa len prvé číslo:
každý pár posúdil model, ktorý jeho scénu nevidel, v oboch receptoch.

    python tools/compare_cv_recipes.py results/cv/scene_cv.json results/cv/scene_cv_p16.json \\
        --names p4_mix p16_full
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--names", nargs=2, default=["A", "B"])
    args = parser.parse_args()

    ra = json.loads(args.a.read_text(encoding="utf-8"))["per_pair"]
    rb = json.loads(args.b.read_text(encoding="utf-8"))["per_pair"]
    ids = sorted(set(ra) & set(rb))
    a = [ra[i][0] for i in ids]
    b = [rb[i][0] for i in ids]
    diff = [y - x for x, y in zip(a, b)]
    rng = random.Random(0)
    boots = sorted(statistics.mean(rng.choice(diff) for _ in diff) for _ in range(10000))
    na, nb = args.names
    print(f"párov: {len(ids)}")
    print(f"{na:<12} nevidené IoU {statistics.mean(a):.4f}")
    print(f"{nb:<12} nevidené IoU {statistics.mean(b):.4f}")
    print(f"{nb} − {na}: {statistics.mean(diff):+.4f}  95 % CI [{boots[250]:+.4f}, {boots[9749]:+.4f}]")
    by_fold = {}
    for i in ids:
        by_fold.setdefault(ra[i][2], []).append(rb[i][0] - ra[i][0])
    print("po foldoch: " + ", ".join(f"{k}: {statistics.mean(v):+.3f} (n={len(v)})" for k, v in sorted(by_fold.items())))
    if scipy_stats is not None:
        w = scipy_stats.wilcoxon(b, a)
        print(f"Wilcoxon p = {w.pvalue:.4g}; {nb} lepší v {sum(d > 0 for d in diff)} z {len(ids)} párov, "
              f"horší v {sum(d < 0 for d in diff)}")


if __name__ == "__main__":
    main()
