"""Obal na B-Free (grip-unina/B-Free, licencia GRIP-UNINA len na nekomerčný výskum).

Kód tretej strany sa nespúšťa cez jeho skripty: odtiaľ sa berie iba definícia siete
(networks.get_network) a normalizácia; váhy sa čítajú cez torch.load(weights_only=True),
aby pickle z cudzieho súboru nemohol spustiť kód.

Vstup: JSON so zoznamom {"key": ..., "path": ...}; výstup: JSON {key: {"logit", "prob", ...}}.
Skóre je logit (>0 = syntetický obraz), ako v main_bfree_single.py.

    python -I tools/edit_detectors/bfree_wrapper.py --jobs jobs.json --out bfree.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party" / "B-Free" / "code"
MODEL_NAME = "BFREE_dino2reg4"


def load_model(device: str):
    import torch
    import yaml
    sys.path.insert(0, str(THIRD_PARTY))
    from networks import get_network  # noqa: E402  (kód tretej strany)

    cfg_path = THIRD_PARTY / "weights" / MODEL_NAME / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # pretrained=False → timm nič nesťahuje, váhy prídu z lokálneho súboru
    model = get_network(cfg["arch"])
    dat = torch.load(THIRD_PARTY / "weights" / MODEL_NAME / cfg["weights_file"],
                     map_location="cpu", weights_only=True)
    model.load_state_dict(dat["model"])
    return model.to(device).eval(), cfg


def main() -> None:
    # -I ignoruje PYTHONIOENCODING → výstup do UTF-8 nastaviť tu
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fp16", action="store_true", help="autocast fp16 (zdieľaná GPU)")
    ap.add_argument("--max-retries", type=int, default=20)
    args = ap.parse_args()

    import torch
    from PIL import Image
    from torchvision import transforms

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    model, cfg = load_model(args.device)
    assert cfg["norm_type"] == "resnet"
    # rovnaká normalizácia ako get_list_norm('resnet') v pôvodnom kóde
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                  std=[0.229, 0.224, 0.225])])
    todo = [j for j in jobs if j["key"] not in results]
    print(f"B-Free: {len(todo)} obrázkov (z {len(jobs)}), fp16={args.fp16}", flush=True)
    for i, job in enumerate(todo):
        img = Image.open(job["path"]).convert("RGB")
        x = tf(img).unsqueeze(0)
        for attempt in range(args.max_retries):
            try:
                t0 = time.time()
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                    y = model(x.to(args.device)).float().cpu().numpy()
                break
            except torch.cuda.OutOfMemoryError:
                # GPU je zdieľaná s inými experimentmi → počkať a skúsiť znova
                torch.cuda.empty_cache()
                print(f"  OOM pri {job['key']}, čakám 60 s (pokus {attempt + 1})", flush=True)
                time.sleep(60)
        else:
            results[job["key"]] = {"error": "oom"}
            continue
        logit = float(y[0, 0]) if y.shape[1] == 1 else float(y[0, 1] - y[0, 0])
        results[job["key"]] = {
            "logit": logit,
            "prob": 1.0 / (1.0 + math.exp(-logit)),
            "width": img.width, "height": img.height,
            "seconds": round(time.time() - t0, 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        if (i + 1) % 25 == 0:
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            print(f"  {i + 1}/{len(todo)}", flush=True)
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("hotovo", flush=True)


if __name__ == "__main__":
    main()
