"""Pseudo-anotácia cudzích fotiek modelom učiteľa pre samoučenie (P61, 13.12.2026).

Učiteľ je model foldu krížovej validácie (scény foldu nevidel). Na každej snímke z externých
sád (ich vlastné anotácie sa zahodia) predpovie masky; inštancie s istotou >= --keep sa zapíšu
ako polygóny YOLO. Snímka, na ktorej je aspoň jedna nejasná inštancia (--ambig <= conf < --keep),
sa vynechá celá: nejasný kus odpadu by v štítkoch chýbal a učil by model, že to odpad nie je.
Snímky bez istej inštancie sa tiež vynechajú (negatíva v mixe už sú).

    python tools/make_pseudo_labels.py --weights W.pt --out DIR --max-images 700 \
        --source datasets/external/click_yolo/images/train --source ...
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", action="append", required=True, help="priečinok so snímkami (opakovateľné)")
    ap.add_argument("--out", required=True, help="výstup v tvare YOLO: images/train, labels/train")
    ap.add_argument("--max-images", type=int, default=700)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--ambig", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    pool = []
    for src in args.source:
        files = sorted(p for p in Path(src).iterdir() if p.suffix.lower() in IMG_EXT)
        pool += [(Path(src).parts[-3] if len(Path(src).parts) >= 3 else "src", p) for p in files]
    random.Random(args.seed).shuffle(pool)

    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "images" / "train").mkdir(parents=True)
    (out / "labels" / "train").mkdir(parents=True)

    model = YOLO(args.weights)
    stats = {"seen": 0, "kept": 0, "no_confident": 0, "ambiguous": 0, "instances": 0, "by_source": {}}
    for tag, path in pool:
        if stats["kept"] >= args.max_images:
            break
        stats["seen"] += 1
        res = model.predict(str(path), imgsz=args.imgsz, conf=args.ambig, retina_masks=False,
                            device=args.device, verbose=False)[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            stats["no_confident"] += 1
            continue
        conf = res.boxes.conf.cpu().numpy()
        if (conf < args.keep).any():
            stats["ambiguous"] += 1
            continue
        lines = []
        for poly in res.masks.xyn:
            if len(poly) < 3:
                continue
            lines.append("0 " + " ".join(f"{x:.5f} {y:.5f}" for x, y in poly))
        if not lines:
            stats["no_confident"] += 1
            continue
        name = f"pseudo_{tag}_{path.stem}"
        shutil.copy2(path, out / "images" / "train" / f"{name}{path.suffix.lower()}")
        (out / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["kept"] += 1
        stats["instances"] += len(lines)
        stats["by_source"][tag] = stats["by_source"].get(tag, 0) + 1
    stats["config"] = vars(args)
    (out / "pseudo_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "config"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
