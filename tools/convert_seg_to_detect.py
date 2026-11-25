"""Prevod YOLO segmentačného datasetu (polygóny) na detekčný (boxy) do NOVÉHO priečinka.

Prečo: RT-DETR je detektor boxov. Ultralytics síce polygóny v úlohe `detect` prevedie sám
(`segments2boxes`) a ponechá si ich pre augmentácie, ale explicitný prevod je potrebný,
keď chceme štítky vidieť / overiť, alebo trénovať bez polygónov (napr. iný framework).
Zdroj sa NIKDY nemení: obrázky sa do cieľa prepoja pevným odkazom (inak skopírujú),
štítky sa zapíšu nanovo ako `cls cx cy w h` (normalizované), box = obal polygónu.
Riadky, ktoré už sú boxy (5 hodnôt), sa prenesú bez zmeny. Prázdne štítky ostanú prázdne.

POZOR pri tréningu: s boxovými štítkami je copy-paste augmentácia bez účinku (potrebuje
polygóny) a rotácia dáva voľnejšie boxy. Pre férové porovnanie s p16 sa preto v jobs/p41_rtdetr_cv.sh
predvolene trénuje na polygónoch; tento prevod je voľba LABELS=detect.

    python tools/convert_seg_to_detect.py --src <dataset so splitmi> --dst <nový priečinok> [--splits train val]
    python tools/convert_seg_to_detect.py --src a --src b --dst mix   # viac zdrojov do jedného
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def seg_line_to_box(line: str) -> str | None:
    """Jeden riadok štítku → `cls cx cy w h`; None pre prázdny alebo chybný riadok."""
    parts = line.split()
    if not parts:
        return None
    if len(parts) == 5:  # už je to box
        return " ".join(parts)
    vals = [float(v) for v in parts[1:]]
    if len(vals) < 6 or len(vals) % 2:
        return None
    xs, ys = vals[0::2], vals[1::2]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    if x1 <= x0 or y1 <= y0:
        return None
    return f"{parts[0]} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert(sources: list[Path], dst: Path, splits: list[str]) -> dict:
    if dst.resolve() in {s.resolve() for s in sources}:
        raise SystemExit("cieľ nesmie byť zdroj")
    stats = {sp: {"images": 0, "boxes": 0, "skipped_lines": 0} for sp in splits}
    for src in sources:
        for sp in splits:
            img_dir, lbl_dir = src / "images" / sp, src / "labels" / sp
            if not img_dir.exists():
                continue
            (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
            (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)
            for img in sorted(img_dir.iterdir()):
                if img.suffix.lower() not in IMAGE_EXT:
                    continue
                out_img = dst / "images" / sp / img.name
                if out_img.exists():
                    raise SystemExit(f"kolízia mien: {img.name} je už v {dst}")
                link_or_copy(img, out_img)
                lbl = lbl_dir / (img.stem + ".txt")
                lines = lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []
                boxes = []
                for line in lines:
                    box = seg_line_to_box(line)
                    if box is None:
                        stats[sp]["skipped_lines"] += int(bool(line.strip()))
                    else:
                        boxes.append(box)
                (dst / "labels" / sp / (img.stem + ".txt")).write_text("\n".join(boxes), encoding="utf-8")
                stats[sp]["images"] += 1
                stats[sp]["boxes"] += len(boxes)
    data = {"path": str(dst.resolve()), "names": {0: "trash"}}
    for sp in splits:
        if (dst / "images" / sp).exists():
            data[sp] = f"images/{sp}"
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, action="append", required=True, help="zdrojový dataset (opakovateľné)")
    ap.add_argument("--dst", type=Path, required=True, help="nový priečinok (nesmie byť zdroj)")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()
    stats = convert(args.src, args.dst, args.splits)
    for sp, s in stats.items():
        print(f"{sp}: obrázkov {s['images']}, boxov {s['boxes']}, vynechaných riadkov {s['skipped_lines']}")
    print(f"zapísané: {args.dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
