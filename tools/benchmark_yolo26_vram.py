"""Peak VRAM of YOLO26 seg inference at 1280 tiles, mirroring inference.py.

Same predict() arguments as launcher/method_scripts/yolo26_seg/inference.py:180
(retina_masks=True is the memory-relevant one: masks come back at full tile
resolution). Peak is driven by the tile batch, not the tile count, because
batches run sequentially -- so one batch is a faithful proxy for a whole photo.

Answers "can this GPU evaluate the larger models at all?". Results for the
8 GB laptop card are recorded in AI/experiments.md (2026-08-14) and drive the
model-size section of AI/hpc_todo.md.

    python tools/benchmark_yolo26_vram.py [path/to/before.png]
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

_PROJEKT = Path(__file__).resolve().parent.parent
TILE = 1280
DEFAULT_SRC = _PROJEKT.parent / "Dataset" / "!masks_for_training" / "4" / "before.png"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
OUT = _PROJEKT / "results" / "benchmark" / "yolo26_vram.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

img = cv2.imread(str(SRC), cv2.IMREAD_COLOR)
h, w = img.shape[:2]
y0 = max(0, h // 2 - TILE // 2)
x0 = max(0, w // 2 - TILE // 2)
tile = img[y0:y0 + TILE, x0:x0 + TILE]
if tile.shape[0] < TILE or tile.shape[1] < TILE:
    pad = np.zeros((TILE, TILE, 3), np.uint8)
    pad[:tile.shape[0], :tile.shape[1]] = tile
    tile = pad
print(f"source {SRC.name} {w}x{h} -> tile {tile.shape}", flush=True)

total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
print(f"GPU {torch.cuda.get_device_name(0)}  {total_gb:.2f} GB total\n", flush=True)

rows = []
for name in ("yolo26m-seg.pt", "yolo26l-seg.pt", "yolo26x-seg.pt"):
    try:
        model = YOLO(name)
    except Exception as exc:
        print(f"{name}: LOAD FAILED {type(exc).__name__}: {exc}", flush=True)
        rows.append({"model": name, "error": f"{type(exc).__name__}: {exc}"})
        continue

    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"{name}  ({params:.1f}M params)", flush=True)

    for bs in (4, 2, 1):
        batch = [tile] * bs
        kw = dict(device=0, imgsz=TILE, conf=0.25, iou=0.7, max_det=300,
                  retina_masks=True, verbose=False)
        try:
            model.predict(source=batch, **kw)                 # warm-up / autocast setup
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            res = model.predict(source=batch, **kw)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
            peak_res = torch.cuda.max_memory_reserved() / 1024 ** 3
            ndet = sum(0 if r.boxes is None else len(r.boxes) for r in res)
            row = {"model": name, "params_m": round(params, 1), "tile_batch": bs,
                   "peak_alloc_gb": round(peak_alloc, 2),
                   "peak_reserved_gb": round(peak_res, 2),
                   "s_per_batch": round(dt, 3),
                   "s_per_tile": round(dt / bs, 3), "detections": ndet}
            print(f"   batch={bs}: peak alloc {peak_alloc:5.2f} GB | reserved "
                  f"{peak_res:5.2f} GB | {dt:5.2f} s ({dt/bs:.2f} s/tile) | {ndet} det",
                  flush=True)
        except torch.cuda.OutOfMemoryError as exc:
            row = {"model": name, "params_m": round(params, 1), "tile_batch": bs,
                   "error": "CUDA OOM"}
            print(f"   batch={bs}: CUDA OUT OF MEMORY", flush=True)
            torch.cuda.empty_cache()
        except Exception as exc:
            row = {"model": name, "tile_batch": bs,
                   "error": f"{type(exc).__name__}: {exc}"}
            print(f"   batch={bs}: FAILED {type(exc).__name__}: {exc}", flush=True)
        rows.append(row)
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("", flush=True)

OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("saved", OUT)
