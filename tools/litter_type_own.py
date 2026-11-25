"""Výrezy kusov z vlastných anotovaných dvojíc pre klasifikátor typu kusu (01.11.2026).

Detektor prejde fotografie pred upratovaním a po poctivom upratovaní (bez vygenerovaných
a totožných „po“, ako v effnet_crop_data.py). Každý nájdený kus dostane označenie:

  nemusor   kus „pred“, ktorý sa s ručnou maskou neprekrýva (< 5 % jeho plochy),
            a každý kus na „po“ poctivého upratania — falošné nálezy detektora;
  ?         kus „pred“, ktorý leží na ručnej maske aspoň z polovice — typ (drobný,
            bežný, veľký) doplní človek do labels.txt;
  vynechaný kusy medzi tým (čiastočne na odpade).

Ku každému kusu sa uložia tri pohľady ako pri TACO (tesný výrez, maska bez pozadia, okolie)
a skupina scény na krížovú validáciu.

    python tools/litter_type_own.py --out <priečinok>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from effnet_crop_data import _after_key, group_of  # noqa: E402
from hybrid_population import excluded_ids, load_derived  # noqa: E402
from metrics.extract_method_metrics import discover_pairs  # noqa: E402
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from method_scripts.yolo26_seg.viz import iter_instance_masks  # noqa: E402
from runners import create_runner  # noqa: E402

MARGIN, CONTEXT, MIN_SIDE, SIZE = 0.15, 2.5, 24, 448
ON_LITTER, OFF_LITTER = 0.5, 0.05


def views(image: np.ndarray, mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x2 - x1, y2 - y1
    if min(w, h) < MIN_SIDE:
        return None
    H, W = mask.shape
    bx1, by1 = int(max(0, x1 - MARGIN * w)), int(max(0, y1 - MARGIN * h))
    bx2, by2 = int(min(W, x2 + MARGIN * w)), int(min(H, y2 + MARGIN * h))
    tight = image[by1:by2, bx1:bx2].copy()
    masked = tight.copy()
    masked[~mask[by1:by2, bx1:bx2]] = 127
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h) * CONTEXT
    context = image[int(max(0, cy - side / 2)):int(min(H, cy + side / 2)), int(max(0, cx - side / 2)):int(min(W, cx + side / 2))]
    return {"tight": tight, "masked": masked, "context": context}


def save_views(out: Path, name: str, v: dict) -> None:
    for kind, img in v.items():
        (out / kind).mkdir(parents=True, exist_ok=True)
        scale = SIZE / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / kind / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runner = create_runner("yolo26_seg")
    model = runner._load_model()
    device = runner._resolve_device()
    class_ids = runner._resolve_class_ids(model)
    cfg = get_effective_config(runner.inference_profile)

    def detect(path: str):
        image = runner._read_color_image(Path(path))
        result, _ms, _tiles = runner._run_predict(model, image, device, class_ids, cfg, InstancePostprocessor(cfg))
        return image, list(iter_instance_masks(result, image.shape[:2]))

    derived = load_derived()
    identical, generated = excluded_ids(derived)
    cache = json.loads((_PROJEKT / "results/freeze/verdict/signals_p16full0.json").read_text(encoding="utf-8"))
    bad_afters = {_after_key(r["after"]) for r in cache if r["id"] in identical | generated}
    pairs, _ = discover_pairs()

    rows, seen_before = [], set()
    for pair in pairs:
        group = group_of(pair["before_path"])
        tag = re.sub(r"[^0-9A-Za-z]+", "_", pair["pair_id"])
        if pair["before_path"] not in seen_before:
            seen_before.add(pair["before_path"])
            image, masks = detect(pair["before_path"])
            gt = cv2.imread(pair["ground_truth_mask_path"], cv2.IMREAD_GRAYSCALE)
            if gt.ndim == 3:  # ultralytics podstrkáva cv2.imread, ktorý vracia vždy tri rozmery
                gt = gt[..., 0]
            if gt.shape[:2] != image.shape[:2]:
                gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = gt > 0
            for i, mask in enumerate(masks):
                on = float((mask & gt).sum()) / max(int(mask.sum()), 1)
                label = "?" if on >= ON_LITTER else "nemusor" if on < OFF_LITTER else None
                v = views(image, mask) if label else None
                if v is None:
                    continue
                name = f"{tag}__b{i + 1:02d}.jpg"
                save_views(args.out, name, v)
                rows.append({"file": name, "label": label, "group": group, "side": "before", "on_mask": round(on, 3)})
        after = pair["after_path"]
        if _after_key(after) in bad_afters or Path(after).stem.lower().startswith("ai_"):
            continue
        image, masks = detect(after)
        for i, mask in enumerate(masks):
            v = views(image, mask)
            if v is None:
                continue
            name = f"{tag}__a{i + 1:02d}.jpg"
            save_views(args.out, name, v)
            rows.append({"file": name, "label": "nemusor", "group": group, "side": "after"})
    (args.out / "index.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    from collections import Counter

    print(Counter((r["label"], r["side"]) for r in rows), "skupín:", len({r["group"] for r in rows}))


if __name__ == "__main__":
    main()
