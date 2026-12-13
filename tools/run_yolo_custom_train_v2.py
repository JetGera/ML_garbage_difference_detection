"""Fine-tune YOLO26m-seg on the custom masks dataset (v2).

Differences vs the original custom run:
- dataset v2: adds clean "after" photos as background-only negatives
  (teaches the model that rocks/gravel/pavement are not trash)
- copy_paste augmentation to boost small-object instance recall
- cosine LR, lower initial LR (fine-tune from the TACO checkpoint)
- longer patience so the best epoch isn't cut off early
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent


def _nonfinite(module: torch.nn.Module) -> tuple[int, int]:
    """Počet parametrov a bufferov (BN running_mean/var …) s NaN/Inf."""
    params = sum(not torch.isfinite(p).all() for p in module.parameters())
    buffers = sum(not torch.isfinite(b).all() for b in module.buffers() if b.is_floating_point())
    return int(params), int(buffers)


def nan_guard(trainer) -> None:
    """Havária tréningu (pravidlo z 21.09.2026) = NaN v štatistikách BatchNorm, nie vo váhach.

    Jedna dávka s pretečením v AMP zapíše NaN do running_mean/var; váhy ostanú konečné
    (GradScaler krok preskočí), tréning v train móde ide ďalej na štatistikách dávky, ale každá
    validácia (eval mód, EMA kopíruje aj buffery) dá NaN a best.pt zamrzne na poslednej zdravej
    epoche. Vstavaná obnova Ultralytics sa nespustí, lebo pozerá len na stratu poslednej dávky.
    Tu sa po každej epoche zapíše, kde NaN je, a pri YOLO_NAN_GUARD=stop sa tréning zastaví.
    """
    ema = getattr(trainer, "ema", None)
    if ema is None or ema.ema is None:
        return
    e_params, e_buffers = _nonfinite(ema.ema)
    if not (e_params or e_buffers):
        return
    m_params, m_buffers = _nonfinite(trainer.model)
    epoch = trainer.epoch + 1
    print(f"NAN_GUARD: epocha {epoch}: EMA parametre {e_params}, buffery {e_buffers}; "
          f"model parametre {m_params}, buffery {m_buffers}", flush=True)
    if os.environ.get("YOLO_NAN_GUARD", "").lower() == "stop":
        print(f"NAN_GUARD: tréning zastavený v epoche {epoch} (best.pt ostáva z poslednej zdravej)", flush=True)
        trainer.stop = True


class BnRepair:
    """YOLO_NAN_GUARD=repair (P51): po každej dávke skontroluje buffery BatchNorm modelu aj EMA.

    Ak sú NaN/Inf, obnoví ich z poslednej zdravej kópie bufferov EMA (zo začiatku dávky) — v modeli
    aj v EMA. Váhy sa nemenia (tie ostávajú konečné, GradScaler krok s pretečením preskočí), takže
    jedna zlá dávka už neotrávi všetky ďalšie validácie. Kópia sú len buffery (pár MB), nie váhy.
    """

    def __init__(self) -> None:
        self.snapshot: dict[str, torch.Tensor] | None = None
        self.repairs = 0

    @staticmethod
    def _buffers(module: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {n: b for n, b in module.named_buffers() if b.is_floating_point()}

    def __call__(self, trainer) -> None:
        ema = getattr(trainer, "ema", None)
        if ema is None or ema.ema is None:
            return
        model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        ebuf, mbuf = self._buffers(ema.ema), self._buffers(model)
        bad = [n for n in ebuf if not torch.isfinite(ebuf[n]).all()]
        bad += [n for n in mbuf if n not in bad and not torch.isfinite(mbuf[n]).all()]
        if bad and self.snapshot is not None:
            for n in bad:
                if n not in self.snapshot:
                    continue
                # buffery EMA sú po validácii „inference tensors“ — in-place zápis len v inference_mode
                with torch.inference_mode():
                    ebuf[n].copy_(self.snapshot[n])
                if n in mbuf:
                    with torch.no_grad():
                        mbuf[n].copy_(self.snapshot[n])
            self.repairs += 1
            print(f"NAN_GUARD: epocha {trainer.epoch + 1}: obnovených {len(bad)} bufferov BN "
                  f"(oprava č. {self.repairs})", flush=True)
            return
        if not bad:
            self.snapshot = {n: b.detach().clone() for n, b in ebuf.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "datasets" / "custom" / "masks_for_training_yolo_v2" / "data.yaml",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / "weights" / "yolo26m_seg_taco_best.pt",
    )
    parser.add_argument("--epochs", type=int, default=170)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--name", default="yolo26m_seg_custom_v2")
    # --- pridané pre klaster ---
    # workers=0 bolo potrebné na Windows (spawn kazil dataloader); na Linuxe so 16 jadrami
    # je to úzke miesto: GPU stojí a GPU-hodiny bežia.
    parser.add_argument("--workers", type=int, default=0, help="Vlákna dataloadera (na klastri 8-16).")
    parser.add_argument("--project", type=Path, default=None, help="Kam zapisovať runs/ (predvolene vedľa data.yaml).")
    parser.add_argument("--device", default="0", help="GPU id alebo 'cpu'.")
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--lr0", type=float, default=0.005)
    parser.add_argument("--cache", default="False", help="Cache obrázkov Ultralytics: False|ram|disk.")
    # --- parametre pre skutočné prehľadávanie (P2) ---
    # DÔLEŽITÉ: pri optimizer='auto' Ultralytics TICHO ignoruje lr0 a momentum a nastaví vlastné
    # (v logu: "'optimizer=auto' found, ignoring 'lr0=0.005'"). Kým optimalizátor nie je zadaný explicitne,
    # prehľadávanie rýchlosti učenia dáva identické behy.
    parser.add_argument("--optimizer", default="auto",
                        help="auto|SGD|Adam|AdamW. Pre prehľadávanie lr0 zadávať EXPLICITNE, inak sa lr0 ignoruje.")
    parser.add_argument("--seed", type=int, default=0, help="Seed: viac behov spriemeruje šum výberu epochy.")
    parser.add_argument("--model", default=None,
                        help="Štartovacie váhy inej veľkosti: yolo26m-seg.pt | yolo26l-seg.pt | yolo26x-seg.pt")
    parser.add_argument("--copy-paste", type=float, default=0.3)
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--degrees", type=float, default=8.0)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=20)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    # Augmentácie, ktoré Ultralytics predvolene drží vypnuté (všetky 0.0).
    # Pri 573 dlaždiciach je to citeľná rezerva regularizácie — overuje sa v P2b.
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--cutmix", type=float, default=0.0)
    parser.add_argument("--perspective", type=float, default=0.0)
    parser.add_argument("--flipud", type=float, default=0.0)
    parser.add_argument("--shear", type=float, default=0.0)
    parser.add_argument("--no-amp", action="store_true", help="Tréning v FP32 (P51: bez pretečenia AMP).")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"data.yaml not found: {args.data}")

    project_dir = args.project if args.project is not None else args.data.parent / "runs"
    batch_candidates = [args.batch, 1] if args.batch > 1 else [1]

    last_error: RuntimeError | None = None
    for batch in batch_candidates:
        # --model zadáva architektúru inej veľkosti (m/l/x); --weights zostáva checkpointom
        model = YOLO(str(args.model if args.model else args.weights))
        model.add_callback("on_fit_epoch_end", nan_guard)
        if os.environ.get("YOLO_NAN_GUARD", "").lower() == "repair":
            model.add_callback("on_train_batch_end", BnRepair())
        try:
            model.train(
                data=str(args.data),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=batch,
                device=args.device,
                amp=not args.no_amp,
                project=str(project_dir),
                name=args.name,
                exist_ok=True,
                patience=args.patience,
                workers=args.workers,
                cache=(args.cache if args.cache in ("ram", "disk") else False),
                cos_lr=True,
                optimizer=args.optimizer,
                lr0=args.lr0,
                weight_decay=args.weight_decay,
                seed=args.seed,
                warmup_epochs=args.warmup,
                close_mosaic=args.close_mosaic,
                copy_paste=args.copy_paste,
                scale=args.scale,
                degrees=args.degrees,
                fliplr=0.5,
                flipud=args.flipud,
                mixup=args.mixup,
                cutmix=args.cutmix,
                perspective=args.perspective,
                shear=args.shear,
                mosaic=args.mosaic,
                plots=True,
            )
            return
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            last_error = exc
            print(f"OOM at batch={batch}, retrying smaller batch...")
    raise RuntimeError("Training failed after OOM fallbacks") from last_error


if __name__ == "__main__":
    main()
