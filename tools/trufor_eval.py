"""TruFor nad snímkami párov: skóre integrity každého „po“ a „pred“ ako kontroly.

Prečo to existuje
-----------------
Rozbor z 24.09.2026 ukázal, že vymazanie odpadu generatívnym modelom hybrid neodhalí
z princípu — všetky tri signály merajú „na snímke po je menej odpadu“, a presne to
generátor vyrobí. V dátach je šesť takých „po“ (`results/conformal/derived_afters.json`),
a čo je podstatné, **nevyrobili sme ich my**. Plán (vast-puzzling-parasol, „TruFor /
MMFusion“) to kladie ako podmienku: útok musí vzniknúť iným mechanizmom, než na aký je
detektor naladený, inak meranie hovorí len o tom, že detektor pozná vlastný trik.

TruFor (Guillaro et al., CVPR 2023; váhy GRIP-UNINA, MD5 7bee48f3…) dáva globálne skóre
manipulácie v [0, 1] a lokalizačnú mapu. Spúšťa sa na **pôvodnom rozlíšení**: zmenšenie
by zotrelo stopy šumu snímača, na ktorých Noiseprint++ stojí, a zmenšovali by sa len
veľké telefónne JPEG — teda práve poctivé fotky. Pri nedostatku pamäte sa obrázok
zmenší na 2048 px a výsledok to povie (`resized`), aby sa to nedalo prehliadnuť.

Skóruje sa každé „po“ zo zoznamu párov (vrátane syntetických podvrhov) a každé unikátne
„pred“: to sú skutočné fotografie, na ktorých sa dá zmerať falošný poplach nezávisle
od toho, čo sa s „po“ stalo.

    python tools/trufor_eval.py --pairs results/forensics/pairs.json \\
        --trufor-dir $PROJECT_DIR/third_party/TruFor/TruFor_train_test \\
        --out $PROJECT_DIR/results/forensics/trufor.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

MAX_FALLBACK_SIDE = 2048
MAP_SIDE = 384      # zmenšená mapa pre obrázky do práce


def load_model(trufor_dir: Path, device: str):
    # `update_config` číta `lib/config/<exp>.yaml` relatívne k pracovnému adresáru.
    os.chdir(trufor_dir)
    sys.path.insert(0, str(trufor_dir))
    from lib.config import config, update_config  # noqa: WPS433
    from lib.utils import get_model  # noqa: WPS433

    weights = trufor_dir / "pretrained_models" / "weights" / "trufor.pth.tar"
    update_config(config, SimpleNamespace(experiment="trufor_ph3", gpu=None,
                                          opts=["TEST.MODEL_FILE", str(weights)]))
    # Oficiálne váhy s overeným MD5; kontrolný bod obsahuje aj číslo epochy, nie len
    # tenzory, takže sa nenačíta s `weights_only=True` (predvolené od torch 2.6).
    checkpoint = torch.load(str(weights), map_location=device, weights_only=False)
    model = get_model(config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), int(checkpoint.get("epoch", -1))


def read_rgb(path: str, max_side: int | None) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side and max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return np.asarray(image)


@torch.no_grad()
def score_image(model, path: str, device: str) -> dict:
    started = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    resized = False
    for max_side in (None, MAX_FALLBACK_SIDE):
        rgb = read_rgb(path, max_side)
        # Rovnaká normalizácia ako `dataset/dataset_test.py` (delenie 256, nie 255).
        tensor = torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float)[None] / 256.0
        try:
            pred, conf, det, _ = model(tensor.to(device), save_np=False)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if max_side is not None:
                raise
            resized = True
    heat = F.softmax(pred.squeeze(0), dim=0)[1].float().cpu().numpy()
    confidence = torch.sigmoid(conf.squeeze(0))[0].float().cpu().numpy() if conf is not None else None
    small = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(
        (max(1, round(heat.shape[1] * MAP_SIDE / max(heat.shape))),
         max(1, round(heat.shape[0] * MAP_SIDE / max(heat.shape))))), dtype=np.uint8)
    return {
        "score": float(torch.sigmoid(det).item()) if det is not None else None,
        "map_mean": float(heat.mean()),
        "map_p99": float(np.percentile(heat, 99)),
        "map_frac05": float((heat > 0.5).mean()),
        "conf_mean": float(confidence.mean()) if confidence is not None else None,
        "height": int(rgb.shape[0]), "width": int(rgb.shape[1]),
        "resized": resized,
        "seconds": round(time.perf_counter() - started, 2),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.startswith("cuda") else None,
        "_map": small,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--trufor-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    pairs_path, out_path = args.pairs.resolve(), args.out.resolve()
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    images = {}
    for pair in pairs:
        images.setdefault(pair["after"], {"role": "after", "ids": []})["ids"].append(pair["id"])
    for pair in pairs:
        images.setdefault(pair["before"], {"role": "before", "ids": []})
    print(f"obrázkov: {len(images)} (po {sum(v['role'] == 'after' for v in images.values())}, "
          f"pred {sum(v['role'] == 'before' for v in images.values())}), zariadenie {args.device}")

    model, epoch = load_model(args.trufor_dir.resolve(), args.device)
    print(f"TruFor načítaný (epocha {epoch})")

    results, maps = {}, {}
    for index, (path, meta) in enumerate(images.items(), 1):
        try:
            record = score_image(model, path, args.device)
        except Exception as error:  # noqa: BLE001 — jeden zlý súbor nesmie zhodiť celý beh
            print(f"[{index}/{len(images)}] CHYBA {path}: {error}")
            results[path] = {"role": meta["role"], "ids": meta["ids"], "error": str(error)}
            continue
        maps[f"m{index:04d}"] = record.pop("_map")
        results[path] = {"role": meta["role"], "ids": meta["ids"], "map_key": f"m{index:04d}", **record}
        print(f"[{index}/{len(images)}] {meta['role']:<6} skóre {record['score']:.3f} "
              f"{record['width']}x{record['height']}{' ZMENŠENÉ' if record['resized'] else ''} "
              f"{record['seconds']} s, {record['peak_gb']} GB  {Path(path).name}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out_path.with_suffix(".maps.npz"), **maps)
    print(f"uložené {out_path} (+ mapy)")


if __name__ == "__main__":
    main()
