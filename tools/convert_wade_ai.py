"""Wade-AI (letsdoitworld/wade-ai, Trash_Detection/trash/dataset) → YOLO-seg, one class.

Source: VIA project files (polygons around trash piles, no classes), ~1370 images in
train/ and val/. Both splits go to `train` here: our model validates only on our own tiles.

Images listed in a VIA file with an empty region list are kept as background (negatives):
several files (`car_trash.json`, `additional_cars*.json`) label car photos with no trash,
which is exactly the kind of false detection our detector makes (parked cars, scene 28).
Images that no VIA file mentions are skipped — unknown, not "clean".

Each output image is tagged in `manifest.json` by source:
  streetview  640×640 Google Street View crops (the bulk; Google's terms restrict reuse,
              so a variant without them can be built with --exclude streetview)
  phone       ≥ 3000 px on the long side
  web         everything else (web images of unknown origin)

  python tools/convert_wade_ai.py --src datasets/external/wade_ai/repo/Trash_Detection/trash/dataset \
      --out datasets/external/wade_yolo
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image


def source_of(size) -> str:
    if tuple(size) == (640, 640):
        return "streetview"
    return "phone" if max(size) >= 3000 else "web"


def load_via(src: Path):
    """{image path: list of polygons or [] (explicit background)}; polygons union over files."""
    found: dict[Path, list] = {}
    for f in sorted(glob.glob(str(src / "*" / "*.json"))):
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        data = data.get("_via_img_metadata", data)
        for v in data.values():
            if not isinstance(v, dict) or "filename" not in v:
                continue
            path = Path(f).parent / v["filename"]
            if not path.exists():
                continue
            regs = v.get("regions") or []
            regs = list(regs.values()) if isinstance(regs, dict) else regs
            polys = []
            for r in regs:
                s = (r or {}).get("shape_attributes") or {}
                xs, ys = s.get("all_points_x") or [], s.get("all_points_y") or []
                if s.get("name") == "polygon" and len(xs) >= 3 and len(xs) == len(ys):
                    polys.append(list(zip(xs, ys)))
            found.setdefault(path, [])
            known = {tuple(p) for p in found[path]}
            found[path].extend(p for p in polys if tuple(p) not in known)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", nargs="*", default=[], choices=["streetview", "phone", "web"])
    args = ap.parse_args()

    found = load_via(args.src)
    img_dir, lab_dir = args.out / "images" / "train", args.out / "labels" / "train"
    if args.out.exists():
        shutil.rmtree(args.out)
    img_dir.mkdir(parents=True)
    lab_dir.mkdir(parents=True)

    manifest, stats = {}, Counter()
    for path, polys in sorted(found.items()):
        with Image.open(path) as im:
            w, h = im.size
        src = source_of((w, h))
        if src in args.exclude:
            stats[f"excluded_{src}"] += 1
            continue
        name = f"wade_{path.parent.name}_{path.stem}"
        lines = []
        for p in polys:
            pts = [(min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)) for x, y in p]
            lines.append("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts))
        shutil.copy2(path, img_dir / f"{name}{path.suffix.lower()}")
        (lab_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        manifest[name] = {"source": src, "objects": len(polys), "size": [w, h]}
        stats[src] += 1
        stats["objects"] += len(polys)
        stats["background" if not polys else "with_trash"] += 1

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/train\nnames:\n  0: trash\n",
        encoding="utf-8")
    print(dict(stats))


if __name__ == "__main__":
    main()
