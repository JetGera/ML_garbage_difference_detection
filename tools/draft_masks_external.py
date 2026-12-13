"""Návrhy masiek predvoleného detektora na cudzích fotkách — prieskum, koľko ručnej opravy treba (13.12.2026).

Pre každú snímku zapíše binárnu masku (biela = odpad, plné rozlíšenie) a náhľad: maska červeným
obrysom, ručné obdĺžniky ohorkov (ak súbor nejaké má) zeleno. Detektor beží presne ako v službe.

    python tools/draft_masks_external.py --data .../lojony_cig_street/frames --out DIR
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "tools"))

from eval_external_butts import load_items  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview-width", type=int, default=1600)
    args = ap.parse_args()

    from method_scripts.yolo26_seg.config import get_effective_config
    from method_scripts.yolo26_seg.postprocess import InstancePostprocessor
    from method_scripts.yolo26_seg.viz import iter_instance_masks
    from runners import create_runner

    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)
    runner = create_runner("yolo26_seg")
    model = runner._load_model()
    device = runner._resolve_device()
    class_ids = runner._resolve_class_ids(model)
    cfg = get_effective_config(runner.inference_profile)
    rows = []
    items = load_items(Path(args.data))
    for n, it in enumerate(items, 1):
        image = runner._read_color_image(Path(it["path"]))
        h, w = image.shape[:2]
        union = np.zeros((h, w), np.uint8)
        k = 0
        try:
            result = runner._run_predict(model, image, device, class_ids, cfg, InstancePostprocessor(cfg))[0]
            for mask in iter_instance_masks(result, (h, w)):
                m = np.asarray(mask).reshape(h, w) > 0
                if m.any():
                    union[m] = 255
                    k += 1
        finally:
            gc.collect()
        stem = f"{it['split']}_{Path(it['file_name']).stem}"
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), union)
        prev = image.copy()
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(prev, contours, -1, (0, 0, 255), max(3, w // 600))
        for (x, y, bw, bh), cat in zip(it["objects"]["bbox"], it["objects"].get("category", [None] * 999)):
            cv2.rectangle(prev, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 200, 0), max(2, w // 900))
        s = args.preview_width / w
        prev = cv2.resize(prev, (args.preview_width, int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "preview" / f"{stem}.jpg"), prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"image": stem, "masks": k, "mask_pixels": int((union > 0).sum()),
                     "butt_boxes": len(it["objects"]["bbox"])})
        print(f"{n}/{len(items)} {stem}: {k} masiek", flush=True)
    (out / "drafts.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
