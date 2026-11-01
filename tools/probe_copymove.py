"""Разведка: ловится ли заплата поиском копирования внутри кадра.

Зачем
-----
Измерение 21.09.2026 показало, что штатная брань анти-тампера (`flat_fill`) не ловит
ни одной реалистичной заплаты, и подкручиванием порога это не лечится: заплата из того же
снимка имеет настоящую текстуру и настоящий шум сенсора, поэтому «неестественно ровной»
не выглядит. Вывод был — нужен другой признак.

Самый прямой кандидат вытекает из устройства самой атаки: **заплата это копия другого
участка того же кадра**. Значит в изображении есть два почти одинаковых куска, разнесённых
в пространстве. Это классическая задача copy-move detection, и её базовый вариант
не требует ни обучения, ни внешних данных.

Что здесь делается
------------------
SIFT-точки изображения сопоставляются сами с собой, отбрасываются совпадения ближе
`--min-shift` пикселей (иначе ловится обычное самоподобие текстуры), оставшиеся
группируются по вектору сдвига. Размер самой большой согласованной группы и есть
признак: у копии он высокий, у нетронутого снимка низкий.

Это **разведка выполнимости, а не готовая защита**. Цель — узнать, разделяет ли признак
две популяции вообще, прежде чем вкладываться в реализацию.

    python tools/probe_copymove.py --attacks <каталог атак> --src-root <Dataset/!masks_for_training>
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
    """(размер крупнейшей согласованной группы, всего точек) для одного изображения."""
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

    # Каждая точка ищет соседей среди ОСТАЛЬНЫХ точек того же изображения.
    # Берём k=3, потому что первый сосед — сама точка.
    matcher = cv2.BFMatcher()
    knn = matcher.knnMatch(desc, desc, k=3)

    offsets: Counter = Counter()
    for group in knn:
        if len(group) < 3:
            continue
        # group[0] — сама точка, сравниваем второго кандидата с третьим (тест Лоу).
        first, second = group[1], group[2]
        if first.distance > ratio * second.distance:
            continue
        p1 = np.array(kp[first.queryIdx].pt)
        p2 = np.array(kp[first.trainIdx].pt)
        shift = p2 - p1
        if np.linalg.norm(shift) < min_shift:
            continue
        # Квантование вектора сдвига: у настоящей копии сдвиг у всех точек одинаковый.
        key = (int(shift[0] // bin_px), int(shift[1] // bin_px))
        offsets[key] += 1

    return (offsets.most_common(1)[0][1] if offsets else 0), len(kp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacks", type=Path, required=True)
    ap.add_argument("--src-root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--level", default="patch", choices=["flat", "blur", "patch"],
                    help="уровень атаки; признак заточен под patch, остальные для сравнения")
    ap.add_argument("--max-side", type=int, default=1600,
                    help="уменьшение перед SIFT: на 12 Мп самосопоставление неподъёмно")
    ap.add_argument("--min-shift", type=int, default=80,
                    help="ниже этого сдвига совпадения даёт обычная текстура, а не копия")
    ap.add_argument("--ratio", type=float, default=0.7)
    ap.add_argument("--bin", type=int, default=16, help="шаг квантования вектора сдвига")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs

    print("=== подделки, уровень %s ===" % args.level)
    fakes = []
    scenes = sorted(p for p in args.attacks.iterdir() if p.is_dir())[: args.limit]
    for s in scenes:
        f = s / ("after_%s.jpg" % args.level)
        if not f.exists():
            continue
        score, kps = copymove_score(f, args.max_side, args.min_shift, args.ratio, args.bin)
        fakes.append(score)
        print("  %-18s группа %3d  (точек %d)" % (s.name, score, kps))

    print()
    print("=== настоящие снимки «после» ===")
    genuine = []
    found, _ = discover_pairs(args.src_root)
    for entry in found[: args.limit]:
        f = Path(entry["after_path"])
        score, kps = copymove_score(f, args.max_side, args.min_shift, args.ratio, args.bin)
        genuine.append(score)
        print("  %-18s группа %3d  (точек %d)" % (str(entry["pair_id"])[:17], score, kps))

    if not fakes or not genuine:
        print("недостаточно данных")
        return

    print()
    print("%-22s %6s %8s %8s %8s" % ("популяция", "n", "медиана", "мин", "макс"))
    print("-" * 58)
    for name, vals in (("подделки", fakes), ("настоящие", genuine)):
        v = sorted(vals)
        print("%-22s %6d %8d %8d %8d" % (name, len(v), v[len(v) // 2], v[0], v[-1]))

    print()
    print("%8s %18s %24s" % ("порог", "поймано подделок", "ложно отвергнуто настоящих"))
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
    print("Лучшее разделение при пороге %d: показатель (доля пойманных − доля ложных) = %.2f"
          % (best[0], best[1]))
    print("Если он близок к нулю, признак популяции не разделяет и направление тупиковое —")
    print("это такой же полезный ответ, как и положительный, и стоит он двадцать минут.")


if __name__ == "__main__":
    main()
