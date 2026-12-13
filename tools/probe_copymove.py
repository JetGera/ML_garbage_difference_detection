"""Prieskum: chytá sa záplata hľadaním kopírovania v rámci snímky?

Prečo
-----
Meranie z 21.09.2026 ukázalo, že štandardná ochrana anti-tamperu (`flat_fill`) nechytí
ani jednu realistickú záplatu a ladením prahu sa to nelieči: záplata z tej istej
snímky má skutočnú textúru a skutočný šum senzora, preto nevyzerá «neprirodzene rovno».
Záver bol — treba iný príznak.

Najpriamejší kandidát vyplýva z podstaty samotného útoku: **záplata je kópia iného
úseku tej istej snímky**. Teda na obraze sú dva takmer rovnaké kusy, vzdialené
v priestore. Je to klasická úloha copy-move detection a jej základný variant
nevyžaduje ani tréning, ani externé dáta.

Čo sa tu robí
------------------
SIFT body obrazu sa porovnávajú samy so sebou, zhody bližšie než
`--min-shift` pixelov sa zahadzujú (inak sa chytá bežná sebapodobnosť textúry), zvyšné
sa zoskupia podľa vektora posunu. Veľkosť najväčšej konzistentnej skupiny je
príznak: pri kópii je vysoká, pri nedotknutej snímke nízka.

Toto je **prieskum realizovateľnosti, nie hotová ochrana**. Cieľ — zistiť, či príznak oddeľuje
dve populácie vôbec, skôr než sa investuje do implementácie.

        python tools/probe_copymove.py --attacks <adresár útokov> --src-root <Dataset/!masks_for_training>
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "metrics"))


def copymove_score(path: Path, max_side: int, min_shift: int,
                   ratio: float, bin_px: int) -> tuple[int, int]:
    """(veľkosť najväčšej konzistentnej skupiny, spolu bodov) pre jeden obrázok."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0, 0
    scale = max_side / max(image.shape[:2])
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    sift = cv2.SIFT_create(nfeatures=4000)
    kp, desc = sift.detectAndCompute(image, None)
    if desc is None or len(kp) < 20:
        return 0, len(kp or [])

    # Každý bod hľadá susedov medzi OSTATNÝMI bodmi toho istého obrázka.
    # Berieme k=3, lebo prvý sused je samotný bod.
    matcher = cv2.BFMatcher()
    knn = matcher.knnMatch(desc, desc, k=3)

    offsets: Counter = Counter()
    for group in knn:
        if len(group) < 3:
            continue
        # group[0] — samotný bod, porovnávame druhého kandidáta s tretím (Loweho test).
        first, second = group[1], group[2]
        if first.distance > ratio * second.distance:
            continue
        p1 = np.array(kp[first.queryIdx].pt)
        p2 = np.array(kp[first.trainIdx].pt)
        shift = p2 - p1
        if np.linalg.norm(shift) < min_shift:
            continue
        # Kvantovanie vektora posunu: pri skutočnej kópii je posun u všetkých bodov rovnaký.
        key = (int(shift[0] // bin_px), int(shift[1] // bin_px))
        offsets[key] += 1

    return (offsets.most_common(1)[0][1] if offsets else 0), len(kp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacks", type=Path, required=True)
    ap.add_argument("--src-root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--level", default="patch", choices=["flat", "blur", "patch"],
                    help="úroveň útoku; príznak je vyladený na patch, ostatné na porovnanie")
    ap.add_argument("--max-side", type=int, default=1600,
                    help="zmenšenie pred SIFT: pri 12 Mpx je sebaporovnanie neúnosné")
    ap.add_argument("--min-shift", type=int, default=80,
                    help="pod týmto posunom dáva zhody bežná textúra, nie kópia")
    ap.add_argument("--ratio", type=float, default=0.7)
    ap.add_argument("--bin", type=int, default=16, help="krok kvantovania vektora posunu")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs

    print("=== podvrhy, úroveň %s ===" % args.level)
    fakes = []
    scenes = sorted(p for p in args.attacks.iterdir() if p.is_dir())[: args.limit]
    for s in scenes:
        f = s / ("after_%s.jpg" % args.level)
        if not f.exists():
            continue
        score, kps = copymove_score(f, args.max_side, args.min_shift, args.ratio, args.bin)
        fakes.append(score)
        print("  %-18s skupina %3d  (bodov %d)" % (s.name, score, kps))

    print()
    print("=== skutočné snímky «po» ===")
    genuine = []
    found, _ = discover_pairs(args.src_root)
    for entry in found[: args.limit]:
        f = Path(entry["after_path"])
        score, kps = copymove_score(f, args.max_side, args.min_shift, args.ratio, args.bin)
        genuine.append(score)
        print("  %-18s skupina %3d  (bodov %d)" % (str(entry["pair_id"])[:17], score, kps))

    if not fakes or not genuine:
        print("nedostatok dát")
        return

    print()
    print("%-22s %6s %8s %8s %8s" % ("populácia", "n", "medián", "min", "max"))
    print("-" * 58)
    for name, vals in (("podvrhy", fakes), ("skutočné", genuine)):
        v = sorted(vals)
        print("%-22s %6d %8d %8d %8d" % (name, len(v), v[len(v) // 2], v[0], v[-1]))

    print()
    print("%8s %18s %24s" % ("prah", "zachytených podvrhov", "falošne zamietnutých skutočných"))
    print("-" * 54)
    best = None
    for thr in range(2, 21):
        caught = sum(1 for v in fakes if v >= thr)
        false_rej = sum(1 for v in genuine if v >= thr)
        tpr, fpr = caught / len(fakes), false_rej / len(genuine)
        if thr <= 12:
            print("%8d %8d (%3.0f%%) %15d (%3.0f%%)" % (thr, caught, 100 * tpr, false_rej, 100 * fpr))
        if best is None or (tpr - fpr) > best[1]:
            best = (thr, tpr - fpr)

    print()
    print("Najlepšie rozdelenie pri prahu %d: ukazovateľ (podiel zachytených − podiel falošných) = %.2f"
          % (best[0], best[1]))
    print("Ak je blízko nuly, príznak populácie nerozdeľuje a smer je slepá ulička —")
    print("je to rovnako užitočná odpoveď ako kladná a stojí dvadsať minút.")


if __name__ == "__main__":
    main()
