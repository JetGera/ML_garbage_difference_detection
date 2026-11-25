"""Falošné nálezy detektora na fotografiách TACO ako príklady „nie odpad“ (02.11.2026).

Vlastné dvojice dali len 53 falošných nálezov (24 na fotografiách pred mimo ručnej masky,
29 na fotografiách po), na učenie filtra „odpad / nie odpad“ je to málo. TACO má ručne
obkreslený všetok odpad na 1500 fotografiách. Kus, ktorý detektor nájde a s obrysmi TACO
sa prekrýva menej ako z 5 %, je falošný nález (tieň, list, kameň) — rovnaké pravidlo
ako pri vlastných fotografiách pred upratovaním, kde platí ručná maska. Kus aspoň z
polovice na obryse je odpad. Obrysy TACO nie sú úplné, preto sa náhodná vzorka
„nie odpad“ prezrie v mriežke.

Ku každému kusu sa uložia tri pohľady ako v litter_type_own.py; skupina na krížovú
validáciu je fotografia.

    python tools/litter_notlitter_taco.py --out datasets/litter_notlitter_taco
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from litter_type_own import OFF_LITTER, ON_LITTER, save_views, views  # noqa: E402
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from method_scripts.yolo26_seg.viz import iter_instance_masks  # noqa: E402
from runners import create_runner  # noqa: E402

TACO = _PROJEKT / "datasets" / "TACO" / "data"


def taco_mask(anns: list, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    for ann in anns:
        for poly in ann.get("segmentation") or []:
            pts = np.asarray(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask > 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    runner = create_runner("yolo26_seg")
    model = runner._load_model()
    device = runner._resolve_device()
    class_ids = runner._resolve_class_ids(model)
    cfg = get_effective_config(runner.inference_profile)

    coco = json.loads((TACO / "annotations.json").read_text(encoding="utf-8"))
    by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    images = coco["images"][: args.limit] if args.limit else coco["images"]

    def predict(image: np.ndarray):
        try:
            return runner._run_predict(model, image, device, class_ids, cfg, InstancePostprocessor(cfg))[0]
        except MemoryError:
            return None  # mimo except sa rámce s veľkými poľami uvoľnia skôr, než sa skúsi menšia fotografia
        finally:
            gc.collect()

    # Priebežný zoznam: po páde (pamäť) beh pokračuje od nasledujúcej fotografie.
    args.out.mkdir(parents=True, exist_ok=True)
    progress = args.out / "progress.jsonl"
    rows, done = [], set()
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add(rec["image"])
            rows.extend(rec["rows"])
    for n, info in enumerate(images, 1):
        if info["id"] in done:
            continue
        path = TACO / info["file_name"]
        # Orientácia z EXIF: obrysy TACO sú v otočených súradniciach.
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        image = np.ascontiguousarray(rgb[:, :, ::-1])
        h, w = image.shape[:2]
        if (w, h) != (info["width"], info["height"]):
            continue
        gt = taco_mask(by_image.get(info["id"], []), h, w)
        result = predict(image)
        if result is None:
            # Stovky kusov na fotografii 4000 px: masky sa nezmestia, fotografia sa zmenší na polovicu.
            h, w = h // 2, w // 2
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            gt = cv2.resize(gt.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            result = predict(image)
        if result is None:
            print(f"preskočená fotografia {info['id']} (pamäť)", flush=True)
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"image": info["id"], "rows": [], "skipped": True}) + "\n")
            continue
        new = []
        for i, mask in enumerate(iter_instance_masks(result, (h, w))):
            on = float((mask & gt).sum()) / max(int(mask.sum()), 1)
            label = "musor" if on >= ON_LITTER else "nemusor" if on < OFF_LITTER else None
            v = views(image, mask) if label else None
            if v is None:
                continue
            name = f"taco{info['id']:04d}__{i + 1:02d}.jpg"
            save_views(args.out, name, v)
            new.append({"file": name, "label": label, "group": f"taco{info['id']}", "on_mask": round(on, 3)})
        rows.extend(new)
        with progress.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"image": info["id"], "rows": new}) + "\n")
        if n % 100 == 0:
            print(f"{n}/{len(images)} fotografií, {Counter(r['label'] for r in rows)}", flush=True)
    (args.out / "index.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(Counter(r["label"] for r in rows), "fotografií s kusmi:", len({r["group"] for r in rows}))


if __name__ == "__main__":
    main()
