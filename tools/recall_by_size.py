"""Полнота детектора по размеру объектов — и сколько это стоит вердикту.

Зачем
-----
На сцене «25 easy» детектор не нашёл окурки на щебне при IoU 0.885 по сцене в целом.
Вопрос «критично ли это» нельзя решить на глаз, потому что у него две разные стороны:

  * **по числу** мелких объектов может быть много — окурков на сцене бывает десяток;
  * **по площади** они почти ничего не весят, а вердикт считается от убыли ПЛОЩАДИ.

Значит мелкий объект, который не нашли, почти не сдвигает вердикт — ЕСЛИ на сцене
есть что-то крупное. Опасны сцены, где мелкое составляет основную долю площади мусора:
там детектор слеп на «до», убыль площади близка к нулю, и настоящая уборка получает
«не убрано». Скрипт находит такие сцены поимённо.

Что считается
-------------
Каждый связный компонент ручной маски — отдельный объект. Объект считается найденным,
если предсказанная маска покрывает не менее `--cover` его пикселей. Площадь — в долях
кадра, чтобы сцены разного разрешения были сравнимы.

    python tools/recall_by_size.py --pairs-root <Dataset/!masks_for_training> --pred-root <results/yolo26_seg>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "metrics"))

# Границы корзин по площади объекта, в долях кадра 12 Мп. 0.0001 кадра это ~1200 px,
# то есть окурок с расстояния в пару метров; 0.001 — пачка или стакан.
BINS = [
    ("крошечные  < 0.01 %", 0.0, 0.0001),
    ("мелкие   0.01–0.1 %", 0.0001, 0.001),
    ("средние   0.1–1 %",   0.001, 0.01),
    ("крупные    > 1 %",    0.01, 1.0),
]


def _artifact_tag(pair: dict) -> str:
    """Имя каталога артефактов — ровно тем же правилом, что и у раннера.

    Имя нельзя выводить из pair_id: для второй пары папки 43 pair_id равен "43#2",
    а раннер строит имя из пути к снимку и называет её "43_pair2". Первая версия
    этого скрипта собирала имя из pair_id и молча читала маски ЧУЖОЙ пары.
    """
    sys.path.insert(0, str(_PROJEKT / "launcher"))
    from method_scripts.yolo26_seg.runner import Yolo26SegRunner
    runner = Yolo26SegRunner.__new__(Yolo26SegRunner)
    return runner._pair_folder_name(Path(pair["before_path"]), Path(pair["after_path"]))


def latest_artifact(pred_root: Path, pair: dict) -> Path | None:
    """Последний каталог артефактов для пары."""
    tag = _artifact_tag(pair)
    cands = sorted(p for p in pred_root.glob("*__" + tag) if (p / "before_masks.png").exists())
    return cands[-1] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-root", type=Path, required=True)
    ap.add_argument("--pred-root", type=Path, required=True,
                    help="каталог с артефактами пайплайна (results/yolo26_seg)")
    ap.add_argument("--cover", type=float, default=0.3,
                    help="доля пикселей объекта, покрытая предсказанием, чтобы он считался найденным")
    ap.add_argument("--small-share", type=float, default=0.5,
                    help="сцена «опасная», если мелкие+крошечные дают больше этой доли площади мусора")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs

    pairs, _ = discover_pairs(args.pairs_root)
    per_bin = {name: {"n": 0, "found": 0, "area": 0.0} for name, _, _ in BINS}
    risky: list[tuple[str, float, float, int]] = []
    missing = 0

    for pair in pairs:
        art = latest_artifact(args.pred_root, pair)
        if art is None:
            missing += 1
            continue
        gt = cv2.imread(str(pair["ground_truth_mask_path"]), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(art / "before_masks.png"), cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            missing += 1
            continue
        # Маски приводятся к 2D: cv2.resize возвращает (h, w, 1), когда одна из сторон
        # исходника равна 1, и тогда поэлементное & с 2D-маской объекта падает.
        if gt.ndim == 3:
            gt = gt[..., 0]
        if pred.ndim == 3:
            pred = pred[..., 0]
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            if pred.ndim == 3:
                pred = pred[..., 0]
        gt_b, pred_b = gt > 0, pred > 0
        frame = float(gt.size)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(gt_b.astype(np.uint8), connectivity=8)
        scene_area = {name: 0.0 for name, _, _ in BINS}
        scene_found_small, scene_small = 0, 0
        for i in range(1, n):
            area_px = stats[i, cv2.CC_STAT_AREA]
            frac = area_px / frame
            obj = labels == i
            found = (pred_b & obj).sum() / max(area_px, 1) >= args.cover
            for name, lo, hi in BINS:
                if lo <= frac < hi:
                    per_bin[name]["n"] += 1
                    per_bin[name]["found"] += int(found)
                    per_bin[name]["area"] += frac
                    scene_area[name] += frac
                    if hi <= 0.001:
                        scene_small += 1
                        scene_found_small += int(found)
                    break

        total = sum(scene_area.values())
        if total > 0:
            small_share = (scene_area[BINS[0][0]] + scene_area[BINS[1][0]]) / total
            if small_share > args.small_share:
                found_share = scene_found_small / scene_small if scene_small else 1.0
                risky.append((str(pair["pair_id"]), small_share, found_share, scene_small))

    total_area = sum(v["area"] for v in per_bin.values()) or 1.0
    total_n = sum(v["n"] for v in per_bin.values()) or 1

    print("сцен разобрано: %d (без артефактов: %d)" % (len(pairs) - missing, missing))
    print("объект считается найденным при покрытии >= %.0f %% его пикселей" % (args.cover * 100))
    print()
    print("%-22s %9s %9s %11s %14s" % ("размер объекта", "объектов", "найдено", "доля числа", "доля площади"))
    print("-" * 70)
    for name, _, _ in BINS:
        v = per_bin[name]
        rate = "%.0f %%" % (100 * v["found"] / v["n"]) if v["n"] else "—"
        print("%-22s %9d %9s %10.0f %% %13.1f %%" % (
            name, v["n"], rate, 100 * v["n"] / total_n, 100 * v["area"] / total_area))

    print()
    print("Сцены, где мелкое и крошечное дают больше %.0f %% площади мусора (%d из %d):"
          % (args.small_share * 100, len(risky), len(pairs) - missing))
    if risky:
        print("%-14s %18s %20s %10s" % ("сцена", "доля мелкого", "из них найдено", "объектов"))
        for pid, share, found, cnt in sorted(risky, key=lambda r: r[2]):
            print("%-14s %17.0f %% %19.0f %% %10d" % (pid[:13], 100 * share, 100 * found, cnt))
    else:
        print("  нет — везде площадь мусора держат средние и крупные объекты")


if __name__ == "__main__":
    main()
