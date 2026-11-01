"""Pravdepodobnosť „znečistené“ pre každý výrez snímky (výrez 0 = celá snímka).

Výrezy aj predspracovanie sú presne tie z EfficientNetClsRunner, takže agregáciu
(0,92·max + 0,08·mean a iné) možno potom prepočítať bez siete.

    python tools/effnet_crop_score.py --weights weights/effnet_crops_fold2.pt \
        --images images.json --out crops_fold2.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from launcher.method_scripts.efficientnet_cls import EfficientNetClsRunner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="JSON so zoznamom ciest k snímkam")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runner = EfficientNetClsRunner("efficientnet", device="auto", weights_path=args.weights.resolve())
    # weights/efficientnet_best.pt vznikol na Windows a v metadátach nesie WindowsPath,
    # ktorý sa na Linuxe nedá rozbaliť; váhy samotné to neovplyvňuje.
    if os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath
    model = runner._load_model()
    device, used = runner._resolve_device()
    model = model.to(device).eval()
    if runner._inference_mode != "binary_checkpoint":
        raise SystemExit(f"váhy sa nenačítali: {runner._inference_mode}")
    paths = json.loads(args.images.read_text(encoding="utf-8"))
    out = {}
    for path in paths:
        image = runner._read_color_image(Path(path))
        out[path] = [round(float(runner._predict_image(model, crop, device)["dirty_prob"]), 6)
                     for crop in runner._build_scoring_crops(image)]
    args.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"{args.weights.name}: {len(out)} snímok, zariadenie {used}")


if __name__ == "__main__":
    main()
