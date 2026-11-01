"""Диагностика: модель действительно ничего не видит или её душат пороги?

Прогоняет одни и те же сцены двумя (или больше) наборами весов при разных порогах
уверенности и печатает число найденных объектов и максимальную уверенность.

Если при conf=0.01 объекты появляются — виноваты пороги в config.py, лечится настройкой.
Если и там пусто — модель действительно не выучила класс, лечится обучением.

    python tools/diag_conf_sweep.py \
        --weights weights/p1_tiles_base_best.pt weights/yolo26m_seg_custom_best.pt \
        --scenes "Dataset/!masks_for_training/13" "Dataset/!masks_for_training/20" \
        --tile 1280 --overlap 0.30
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

CONFS = [0.001, 0.01, 0.05, 0.12, 0.25]


def tile_starts(size: int, tile: int, stride: int) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, max(1, size - tile + 1), max(1, stride)))
    last = max(0, size - tile)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def find_before(scene: Path) -> Path | None:
    for p in sorted(scene.iterdir()):
        if p.is_file() and p.stem.lower().startswith("before"):
            return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, type=Path)
    ap.add_argument("--scenes", nargs="+", required=True, type=Path)
    ap.add_argument("--tile", type=int, default=1280)
    ap.add_argument("--overlap", type=float, default=0.30)
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    from ultralytics import YOLO

    scenes = []
    for s in args.scenes:
        b = find_before(s)
        if b is None:
            print("нет before в %s" % s)
            continue
        img = cv2.imread(str(b))
        if img is None:
            print("не читается %s" % b)
            continue
        scenes.append((s.name, img))
    if not scenes:
        raise SystemExit("нет пригодных сцен")

    stride = max(32, args.tile - int(args.tile * args.overlap))
    print("тайл %d, шаг %d, imgsz %d\n" % (args.tile, stride, args.imgsz))

    header = "%-28s %-10s" % ("веса", "сцена") + "".join("%12s" % ("conf=%g" % c) for c in CONFS)
    print(header)
    print("-" * len(header))

    for w in args.weights:
        if not w.exists():
            print("НЕТ ФАЙЛА: %s" % w)
            continue
        model = YOLO(str(w))
        for name, img in scenes:
            h, wid = img.shape[:2]
            tiles = [
                img[y : min(h, y + args.tile), x : min(wid, x + args.tile)]
                for y in tile_starts(h, args.tile, stride)
                for x in tile_starts(wid, args.tile, stride)
            ]
            padded = []
            for t in tiles:
                th, tw = t.shape[:2]
                if th < args.tile or tw < args.tile:
                    p = np.zeros((args.tile, args.tile, 3), dtype=t.dtype)
                    p[:th, :tw] = t
                    padded.append(p)
                else:
                    padded.append(t)

            row = "%-28s %-10s" % (w.name[:27], name[:9])
            for conf in CONFS:
                total, best = 0, 0.0
                for i in range(0, len(padded), 4):
                    res = model.predict(
                        source=padded[i : i + 4], imgsz=args.imgsz, conf=conf,
                        device=args.device, verbose=False, retina_masks=True, max_det=300,
                    )
                    for r in res:
                        b = getattr(r, "boxes", None)
                        if b is None or b.conf is None:
                            continue
                        c = b.conf.detach().cpu().numpy()
                        total += len(c)
                        if len(c):
                            best = max(best, float(c.max()))
                row += "%12s" % ("%d/%.2f" % (total, best))
            print(row)
        del model

    print("\nв ячейке: <число объектов>/<максимальная уверенность>")
    print("если при conf=0.001 объектов нет — модель не выучила класс;")
    print("если есть, но при 0.12 исчезают — виноваты пороги в config.py")


if __name__ == "__main__":
    main()
