"""CLICK Trash (Mendeley Data 10.17632/htcvvz6fm2.2, CC BY 4.0) -> YOLO-seg, jedna trieda „trash“.

1126 fotografií z telefónu (prevažne 3072×3072): pôda, lístie, tráva, štrk. Polygóny navrhol
SAM 3 a všetky boli ručne skontrolované a opravené. Používa sa sada „single class“ (COCO
`instances_*.json`); všetky tri delenia (train/val/test) idú do tréningu, lebo sa hodnotí na
našich scénach. Snímky bez odpadu (4) ostávajú ako pozadie s prázdnym súborom značiek.

    python tools/convert_click_trash.py --src <rozbalený data.zip> --out datasets/external/click_yolo
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    coco_files = sorted(p for p in args.src.rglob("instances_*.json")
                        if "single" in str(p).casefold())
    if not coco_files:
        raise SystemExit(f"v {args.src} nie sú instances_*.json zo sady single class")
    images_on_disk = {p.name.casefold(): p for p in args.src.rglob("*")
                      if p.suffix.casefold() in {".jpg", ".jpeg", ".png"}}

    img_dir, lab_dir = args.out / "images" / "train", args.out / "labels" / "train"
    if args.out.exists():
        shutil.rmtree(args.out)
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)

    stats = Counter()
    for cf in coco_files:
        split = cf.stem.replace("instances_", "")
        coco = json.loads(cf.read_text(encoding="utf-8"))
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        for im in coco["images"]:
            src = images_on_disk.get(Path(im["file_name"]).name.casefold())
            if src is None:
                stats["missing_image"] += 1
                continue
            w, h = float(im["width"]), float(im["height"])
            lines = []
            for a in anns.get(im["id"], []):
                seg = a.get("segmentation")
                if not isinstance(seg, list):  # RLE — v tejto sade sa nečaká
                    stats["skipped_rle"] += 1
                    continue
                for poly in seg:
                    if len(poly) < 6:
                        continue
                    pts = [(min(max(poly[i] / w, 0.0), 1.0), min(max(poly[i + 1] / h, 0.0), 1.0))
                           for i in range(0, len(poly) - 1, 2)]
                    lines.append("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts))
                    stats["polygons"] += 1
            stem = "click_" + split + "_" + src.stem.replace(" ", "_").replace("(", "").replace(")", "")
            shutil.copy2(src, img_dir / f"{stem}{src.suffix.lower()}")
            (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            stats["images"] += 1
            stats["background" if not lines else "with_trash"] += 1
            stats[f"split_{split}"] += 1

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/train\nnames:\n  0: trash\n",
        encoding="utf-8")
    print(dict(stats))
    if stats["images"] < 1000 or stats["missing_image"]:
        raise SystemExit("CHYBA: neúplná konverzia")


if __name__ == "__main__":
    main()
