"""Tréning RT-DETR (detekcia boxov) na tých istých dátach ako recept `p16_full` (pokus P41-RTDETR).

Dáta: tie isté dlaždice a štítky ako YOLO26-seg. Štítky sú polygóny; Ultralytics ich v úlohe
`detect` sám prevedie na boxy (`verify_image_label` → `segments2boxes`) a segmenty si ponechá,
takže rotácia aj copy-paste prepočítajú tesné boxy z polygónov. Konverzia štítkov nie je potrebná.

Recept: rovnaké epochy, rozlíšenie, batch, augmentácie a dáta ako p16 (P27). Odlišný je len
optimalizátor — RT-DETR je transformer a so SGD lr 0.01 nekonverguje; berie sa jeho odporúčaný
AdamW, lr 1e-4, weight decay 1e-4 (Ultralytics / pôvodný článok RT-DETR).

    python tools/run_rtdetr_train.py --data <data.yaml> --name p41_rtdetr_fold0_s0 --project results/runs
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default=str(REPO_ROOT / "weights" / "third_party" / "rtdetr" / "rtdetr-l.pt"))
    ap.add_argument("--project", type=Path, default=REPO_ROOT / "results" / "runs")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--fraction", type=float, default=1.0, help="podiel tréningových snímok (len na rýchly test)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--plots", action="store_true")
    # Augmentácie ako tools/run_yolo_custom_train_v2.py (predvolené hodnoty p16 / P27).
    ap.add_argument("--copy-paste", type=float, default=0.3)
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--degrees", type=float, default=8.0)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=20)
    args = ap.parse_args()

    from ultralytics import RTDETR
    from run_yolo_custom_train_v2 import BnRepair, nan_guard

    model = RTDETR(args.model)
    # Rovnaká kontrola NaN ako pri YOLO (AMP pretečenie; P27 sa zrútil v 7 zo 16 behov).
    model.add_callback("on_fit_epoch_end", nan_guard)
    if os.environ.get("YOLO_NAN_GUARD", "").lower() == "repair":
        model.add_callback("on_train_batch_end", BnRepair())
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, amp=not args.no_amp, project=str(args.project), name=args.name,
        exist_ok=True, patience=args.patience, workers=args.workers, seed=args.seed,
        optimizer=args.optimizer, lr0=args.lr0, weight_decay=args.weight_decay,
        warmup_epochs=args.warmup, cos_lr=True, close_mosaic=args.close_mosaic,
        copy_paste=args.copy_paste, scale=args.scale, degrees=args.degrees, fliplr=0.5,
        mosaic=args.mosaic, fraction=args.fraction, plots=args.plots,
    )


if __name__ == "__main__":
    main()
