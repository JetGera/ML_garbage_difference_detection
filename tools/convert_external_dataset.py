"""Конвертация внешних наборов в YOLO-seg формат с единым классом «мусор».

Зачем единый класс: наш детектор обучается как одноклассовый (`trash`), а внешние наборы
размечены по-своему — DWSD различает 14 материалов, BePLi свои категории. Для дообучения
нас интересует «мусор против фона», поэтому все классы сводятся в один. Схема взята из
detect-waste, где аннотации восьми наборов сведены к бинарному `litter`.

Поддерживаемые источники:
  dwsd  — маски PNG в оттенках серого, значение пикселя = номер класса (0 = фон)
  masks — то же, но произвольный каталог с парами Image/Mask

    python tools/convert_external_dataset.py --source dwsd \\
        --root datasets/external/DSWD --out datasets/external/dwsd_yolo
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import yaml


def mask_to_polygons(binary: np.ndarray, min_area: int) -> list[list[tuple[float, float]]]:
    """Контуры бинарной маски -> полигоны. Та же логика, что в build_custom_yolo_dataset."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        pts = c.squeeze(axis=1)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        out.append([(float(x), float(y)) for x, y in pts])
    return out


def write_label(path: Path, polys, w: int, h: int) -> None:
    lines = []
    for poly in polys:
        coords = []
        for x, y in poly:
            coords.append("%.6f" % (x / w))
            coords.append("%.6f" % (y / h))
        if coords:
            lines.append("0 " + " ".join(coords))
    path.write_text("\n".join(lines), encoding="utf-8")


def convert_pairs(img_dir: Path, mask_dir: Path, out_root: Path, split: str,
                  min_area: int, jpeg_quality: int) -> tuple[int, int, int]:
    """Возвращает (записано, объектов, пропущено)."""
    (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    written = objects = skipped = 0

    # Маски именуются иначе, чем изображения (img_0.png -> mask_0.png), поэтому
    # сопоставляем по числовому хвосту имени, а не по полному совпадению.
    masks_by_key: dict[str, Path] = {}
    for m in mask_dir.iterdir():
        if not m.is_file():
            continue
        digits = "".join(ch for ch in m.stem if ch.isdigit())
        if digits:
            masks_by_key[digits] = m

    for img_path in images:
        key = "".join(ch for ch in img_path.stem if ch.isdigit())
        mask_path = masks_by_key.get(key)
        if mask_path is None:
            skipped += 1
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            skipped += 1
            continue
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Все ненулевые классы -> один класс «мусор».
        binary = (mask > 0).astype(np.uint8) * 255
        polys = mask_to_polygons(binary, min_area)
        if not polys:
            skipped += 1
            continue

        stem = "dwsd_%s" % key
        cv2.imwrite(str(out_root / "images" / split / (stem + ".jpg")), image,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        write_label(out_root / "labels" / split / (stem + ".txt"), polys,
                    image.shape[1], image.shape[0])
        written += 1
        objects += len(polys)
    return written, objects, skipped



def _rle_to_polys(seg, width: int, height: int, min_area: int) -> list[list[float]]:
    """RLE-маска COCO -> нормированные полигоны.

    BePLi v2 хранит ВСЕ 118 572 аннотации в RLE, а не полигонами — первый прогон
    конвертера из-за этого дал ноль объектов. Декодирование сжатого RLE делает
    pycocotools; писать свой декодер незачем, пакет маленький и нужен только здесь.
    """
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return []
    rle = seg
    if isinstance(seg.get("counts"), list):        # несжатый RLE
        rle = mask_utils.frPyObjects(seg, height, width)
    binary = mask_utils.decode(rle)
    if binary.ndim == 3:
        binary = binary[..., 0]
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        pts = c.squeeze(axis=1)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        coords: list[float] = []
        for x, y in pts:
            coords.append(float(x) / width)
            coords.append(float(y) / height)
        if len(coords) >= 6:
            out.append(coords)
    return out


def _poly_from_segmentation(seg, width: int, height: int,
                            min_area: int = 0) -> list[list[float]]:
    """Полигоны из поля COCO `segmentation`; RLE декодируется через pycocotools."""
    if isinstance(seg, dict):
        return _rle_to_polys(seg, width, height, min_area)
    out: list[list[float]] = []
    for poly in seg:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        coords = []
        for i in range(0, len(poly) - 1, 2):
            x = min(max(float(poly[i]), 0.0), float(width))
            y = min(max(float(poly[i + 1]), 0.0), float(height))
            coords.append(x / width)
            coords.append(y / height)
        if len(coords) >= 6:
            out.append(coords)
    return out


def convert_coco(root: Path, out_root: Path, val_ratio: float, min_area: int,
                 jpeg_quality: int, seed: int, max_images: int | None) -> None:
    """COCO instance segmentation -> YOLO-seg, все классы сводятся в один `trash`."""
    anns = sorted(root.rglob("*.json"))
    if not anns:
        raise SystemExit("не найден JSON с аннотациями под %s" % root)
    # Берём самый крупный JSON: рядом обычно лежат мелкие служебные файлы.
    ann_path = max(anns, key=lambda p: p.stat().st_size)
    print("аннотации: %s (%.1f МБ)" % (ann_path, ann_path.stat().st_size / 1e6))
    data = json.loads(ann_path.read_text(encoding="utf-8"))

    images = {img["id"]: img for img in data.get("images", [])}
    by_image: dict[int, list] = {}
    for a in data.get("annotations", []):
        by_image.setdefault(a["image_id"], []).append(a)
    print("изображений в аннотациях: %d, аннотаций: %d" % (len(images), sum(len(v) for v in by_image.values())))

    # Разыскиваем файлы по имени: в архиве картинки могут лежать глубже, чем указано.
    files_by_name: dict[str, Path] = {}
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            files_by_name.setdefault(f.name, f)

    ids = sorted(by_image)
    random.Random(seed).shuffle(ids)
    if max_images:
        ids = ids[:max_images]
    n_val = int(len(ids) * val_ratio)
    split_of = {i: ("val" if k < n_val else "train") for k, i in enumerate(ids)}

    for sp in ("train", "val"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    written = objects = skipped_rle = skipped_small = missing = 0
    for image_id in ids:
        meta = images.get(image_id)
        if meta is None:
            missing += 1
            continue
        src = files_by_name.get(Path(meta["file_name"]).name)
        if src is None:
            missing += 1
            continue
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            missing += 1
            continue
        h, w = image.shape[:2]

        lines = []
        for a in by_image[image_id]:
            # Порог по площади проверяем ПОСЛЕ декодирования: поле `area` в COCO
            # у части наборов заполнено иначе, чем площадь маски в пикселях.
            polys = _poly_from_segmentation(a.get("segmentation"), w, h, min_area)
            if not polys:
                if isinstance(a.get("segmentation"), dict):
                    skipped_rle += 1
                else:
                    skipped_small += 1
                continue
            for coords in polys:
                lines.append("0 " + " ".join("%.6f" % v for v in coords))
        if not lines:
            continue

        sp = split_of[image_id]
        stem = "bepli_%d" % image_id
        cv2.imwrite(str(out_root / "images" / sp / (stem + ".jpg")), image,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        (out_root / "labels" / sp / (stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        written += 1
        objects += len(lines)

    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "trash"},
    }
    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print()
    print("ИТОГО: %d изображений, %d объектов" % (written, objects))
    print("пропущено: не удалось декодировать RLE %d, пустых/мелких %d, файл не найден %d"
          % (skipped_rle, skipped_small, missing))
    if skipped_rle and not written:
        print("ВНИМАНИЕ: не декодирован ни один RLE — установите pycocotools")
    if written:
        print("объектов на изображение: %.1f" % (objects / written))
    print("data.yaml -> %s" % (out_root / "data.yaml"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["dwsd", "masks", "coco"], default="dwsd")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=50)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--val-ratio", type=float, default=0.1, help="только для --source coco")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=None,
                    help="ограничить число изображений (быстрая проверка конвертера)")
    args = ap.parse_args()

    if args.source == "coco":
        convert_coco(args.root, args.out, args.val_ratio, args.min_area,
                     args.jpeg_quality, args.seed, args.max_images)
        return

    if args.source == "dwsd":
        splits = [("Train", "train"), ("Test", "val")]
    else:
        splits = [("", "train")]

    total_w = total_o = total_s = 0
    for src_split, dst_split in splits:
        base = args.root / src_split if src_split else args.root
        img_dir, mask_dir = base / "Image", base / "Mask"
        if not (img_dir.is_dir() and mask_dir.is_dir()):
            print("пропуск %s: нет Image/Mask" % base)
            continue
        w, o, s = convert_pairs(img_dir, mask_dir, args.out, dst_split,
                                args.min_area, args.jpeg_quality)
        print("%-6s -> %-6s: записано %d, объектов %d, пропущено %d" % (
            src_split or ".", dst_split, w, o, s))
        total_w += w
        total_o += o
        total_s += s

    data = {
        "path": str(args.out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "trash"},
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print()
    print("ИТОГО: %d изображений, %d объектов, пропущено %d" % (total_w, total_o, total_s))
    print("data.yaml -> %s" % (args.out / "data.yaml"))
    if total_w:
        print("объектов на изображение: %.1f" % (total_o / total_w))


if __name__ == "__main__":
    main()
