"""Konverzia externých datasetov do formátu YOLO-seg s jednou triedou «odpad».

Prečo jedna trieda: náš detektor sa trénuje ako jednotriedny (`trash`), ale externé datasety
sú označené po svojom — DWSD rozlišuje 14 materiálov, BePLi má vlastné kategórie. Pre doladenie
nás zaujíma «odpad oproti pozadiu», preto sa všetky triedy zlučujú do jednej. Schéma je prevzatá z
detect-waste, kde sú anotácie ôsmich datasetov zjednotené do binárnej `litter`.

Podporované zdroje:
    dwsd  — masky PNG v odtieňoch sivej, hodnota pixelu = číslo triedy (0 = pozadie)
    masks — to isté, ale ľubovoľný adresár s pármi Image/Mask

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
    """Kontúry binárnej masky -> polygóny. Rovnaká logika ako v build_custom_yolo_dataset."""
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
    """Vracia (zapísané, objektov, preskočené)."""
    (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    written = objects = skipped = 0

    # Masky sa pomenúvajú inak než obrázky (img_0.png -> mask_0.png), preto
    # priraďujeme podľa číselného konca názvu, nie podľa úplnej zhody.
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

        # Všetky nenulové triedy -> jedna trieda «odpad».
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
    """RLE maska COCO -> normalizované polygóny.

    BePLi v2 ukladá VŠETKÝCH 118 572 anotácií v RLE, nie polygónmi — prvý beh
    konvertora preto dal nula objektov. Dekódovanie komprimovaného RLE robí
    pycocotools; písať vlastný dekodér netreba, balík je malý a potrebný iba tu.
    """
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return []
    rle = seg
    if isinstance(seg.get("counts"), list):        # nekomprimovaný RLE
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
    """Polygóny z poľa COCO `segmentation`; RLE sa dekóduje cez pycocotools."""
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
    """COCO instance segmentation -> YOLO-seg, všetky triedy sa zlučujú do jednej `trash`."""
    anns = sorted(root.rglob("*.json"))
    if not anns:
        raise SystemExit("JSON s anotáciami sa nenašiel pod %s" % root)
    # Berieme najväčší JSON: vedľa zvyčajne ležia drobné pomocné súbory.
    ann_path = max(anns, key=lambda p: p.stat().st_size)
    print("anotácie: %s (%.1f MB)" % (ann_path, ann_path.stat().st_size / 1e6))
    data = json.loads(ann_path.read_text(encoding="utf-8"))

    images = {img["id"]: img for img in data.get("images", [])}
    by_image: dict[int, list] = {}
    for a in data.get("annotations", []):
        by_image.setdefault(a["image_id"], []).append(a)
    print("obrázkov v anotáciách: %d, anotácií: %d" % (len(images), sum(len(v) for v in by_image.values())))

    # Súbory hľadáme podľa názvu: v archíve môžu byť obrázky hlbšie, než je uvedené.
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
            # Prah plochy kontrolujeme PO dekódovaní: pole `area` v COCO
            # je pri časti datasetov vyplnené inak než plocha masky v pixeloch.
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
    print("SPOLU: %d obrázkov, %d objektov" % (written, objects))
    print("preskočené: nepodarilo sa dekódovať RLE %d, prázdnych/malých %d, súbor nenájdený %d"
          % (skipped_rle, skipped_small, missing))
    if skipped_rle and not written:
        print("POZOR: nedekódoval sa ani jeden RLE — nainštalujte pycocotools")
    if written:
        print("objektov na obrázok: %.1f" % (objects / written))
    print("data.yaml -> %s" % (out_root / "data.yaml"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["dwsd", "masks", "coco"], default="dwsd")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=50)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--val-ratio", type=float, default=0.1, help="iba pre --source coco")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=None,
                    help="obmedziť počet obrázkov (rýchla kontrola konvertora)")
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
            print("preskočené %s: chýba Image/Mask" % base)
            continue
        w, o, s = convert_pairs(img_dir, mask_dir, args.out, dst_split,
                                args.min_area, args.jpeg_quality)
        print("%-6s -> %-6s: zapísané %d, objektov %d, preskočené %d" % (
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
    print("SPOLU: %d obrázkov, %d objektov, preskočené %d" % (total_w, total_o, total_s))
    print("data.yaml -> %s" % (args.out / "data.yaml"))
    if total_w:
        print("objektov na obrázok: %.1f" % (total_o / total_w))


if __name__ == "__main__":
    main()
