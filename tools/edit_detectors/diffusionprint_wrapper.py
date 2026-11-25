"""Obal na DiffusionPrint (mever-team/diffusionprint): TruFor s odtlačkom DiffusionPrint
namiesto noiseprint++, natrénovaný na TGIF (inpainting SD2/SDXL/Flux).

Z kódu tretej strany sa berie iba definícia siete (TruFor/models, TruFor/config.py);
predspracovanie je prepísané podľa TruFor/evaluate.py: dlhšia strana nad 1024 px sa
zmenší na 1024 (cv2.INTER_LINEAR ako albumentations LongestMaxSize), pixely / 256.
Váhy (Hugging Face giakoupg/diffusionprint, CC-BY-4.0) sa čítajú cez weights_only=True.
NP_WEIGHTS a PRETRAINED sa vypnú — všetko potrebné je v kontrolnom bode.

Výstup: JSON {key: {"det": sigmoid detekcie, štatistiky mapy, ...}} a NPZ s mapami
(uint8, rozlíšenie vstupu siete).

    python -I tools/edit_detectors/diffusionprint_wrapper.py --jobs jobs.json \\
        --out dprint.json --maps dprint_maps.npz --fp16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party" / "diffusionprint" / "TruFor"
CKPT = THIRD_PARTY / "weights" / "trufor_diffusionprint_tgif" / "ckpt.pth"
MAX_DIM = 1024


def load_model(device: str):
    import torch
    sys.path.insert(0, str(THIRD_PARTY))
    from config import _C  # noqa: E402  (kód tretej strany)
    from models.cmx.builder_np_conf import myEncoderDecoder  # noqa: E402

    cfg = _C.clone()
    cfg.defrost()
    cfg.merge_from_file(str(THIRD_PARTY / "trufor_diffusionprint.yaml"))
    # inicializačné váhy netreba (a nie sú stiahnuté) — prepíše ich kontrolný bod
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.EXTRA.NP_WEIGHTS = ""
    cfg.freeze()
    model = myEncoderDecoder(cfg=cfg)
    # kontrolný bod obsahuje aj numpy skaláre (metriky z tréningu) → povoliť iba tie,
    # stále bez ľubovoľného kódu z pickle
    import numpy as np
    safe = [np._core.multiarray.scalar, np.dtype] + [
        getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    print("kontrolný bod:", {k: (v if not hasattr(v, "keys") else f"<{len(v)} kľúčov>")
                              for k, v in ck.items()}, flush=True)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval()


def preprocess(path: str):
    import cv2
    import numpy as np
    import torch
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h0, w0 = img.shape[:2]
    if max(h0, w0) > MAX_DIM:
        s = MAX_DIM / max(h0, w0)
        img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 256.0
    return x.unsqueeze(0), (h0, w0)


def main() -> None:
    # -I ignoruje PYTHONIOENCODING → výstup do UTF-8 nastaviť tu
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--max-retries", type=int, default=20)
    args = ap.parse_args()

    import numpy as np
    import torch

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    out_path, maps_path = Path(args.out), Path(args.maps)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    maps = dict(np.load(maps_path)) if maps_path.exists() else {}

    model = load_model(args.device)
    todo = [j for j in jobs if j["key"] not in results]
    print(f"DiffusionPrint: {len(todo)} obrázkov (z {len(jobs)}), fp16={args.fp16}", flush=True)
    for i, job in enumerate(todo):
        x, (h0, w0) = preprocess(job["path"])
        for attempt in range(args.max_retries):
            try:
                t0 = time.time()
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                    pred, conf, det, _ = model(x.to(args.device))
                pred_map = torch.softmax(pred.float(), dim=1)[0, 1].cpu().numpy()
                conf_map = torch.sigmoid(conf.float())[0, 0].cpu().numpy()
                det_score = float(torch.sigmoid(det.float()).item())
                break
            except torch.cuda.OutOfMemoryError:
                # GPU je zdieľaná → počkať 60 s a skúsiť znova
                torch.cuda.empty_cache()
                print(f"  OOM pri {job['key']}, čakám 60 s (pokus {attempt + 1})", flush=True)
                time.sleep(60)
        else:
            results[job["key"]] = {"error": "oom"}
            continue
        map_key = f"m{len(maps):05d}"
        maps[map_key] = (pred_map * 255).clip(0, 255).astype(np.uint8)
        results[job["key"]] = {
            "det": det_score,
            "map_mean": float(pred_map.mean()),
            "map_p99": float(np.percentile(pred_map, 99)),
            "map_frac05": float((pred_map > 0.5).mean()),
            "conf_mean": float(conf_map.mean()),
            "map_key": map_key,
            "orig_height": h0, "orig_width": w0,
            "net_height": int(x.shape[2]), "net_width": int(x.shape[3]),
            "seconds": round(time.time() - t0, 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        if (i + 1) % 25 == 0:
            np.savez_compressed(maps_path, **maps)
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            print(f"  {i + 1}/{len(todo)}", flush=True)
    np.savez_compressed(maps_path, **maps)
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("hotovo", flush=True)


if __name__ == "__main__":
    main()
