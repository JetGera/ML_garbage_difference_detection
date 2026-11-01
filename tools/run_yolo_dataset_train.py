"""Build the custom masks dataset and train YOLO26m-seg on it."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO

from tools.build_custom_yolo_dataset import (
    DEFAULT_OUT_ROOT,
    DEFAULT_SRC_ROOT,
    build_dataset,
    write_data_yaml,
)

DEFAULT_IMGSZ_CANDIDATES = (1280, 1024, 768, 640)
DEFAULT_TACO_WEIGHTS = REPO_ROOT / "weights" / "yolo26m_seg_taco_best.pt"
DEFAULT_TACO_RUN_BEST = (
    REPO_ROOT / "datasets" / "TACO" / "yolo_seg" / "runs" / "yolo26m_seg_taco" / "weights" / "best.pt"
)
DEFAULT_RUN_NAME = "yolo26m_seg_custom"
DEFAULT_CANONICAL_WEIGHTS = REPO_ROOT / "weights" / "yolo26m_seg_custom_best.pt"


def _prepare_dataset(src_root: Path, out_root: Path, rebuild: bool) -> Path:
    data_yaml = out_root / "data.yaml"
    if rebuild and out_root.exists():
        for subdir in ("images", "labels"):
            target = out_root / subdir
            if target.exists():
                shutil.rmtree(target)
        if data_yaml.exists():
            data_yaml.unlink()

    if not data_yaml.exists():
        for split in ("train", "val", "test"):
            (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        build_dataset(
            src_root=src_root,
            out_root=out_root,
            train_ratio=0.8,
            val_ratio=0.1,
            min_area=50,
            dry_run=False,
            limit=None,
            exclude_dirs={"bonus"},
        )
        write_data_yaml(out_root)

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config was not created: {data_yaml}")
    return data_yaml


def _copy_best_weights(run_dir: Path, dest: Path) -> Path | None:
    best_weight = run_dir / "weights" / "best.pt"
    if not best_weight.exists():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weight, dest)
    return dest


def _resolve_initial_weights(weights: Path | None, fresh: bool) -> Path:
    if weights is not None:
        candidate = Path(weights)
        if not candidate.exists():
            raise FileNotFoundError(f"Weights not found: {candidate}")
        return candidate

    if fresh:
        for candidate in (DEFAULT_TACO_WEIGHTS, DEFAULT_TACO_RUN_BEST, REPO_ROOT / "yolo26m-seg.pt"):
            if candidate.exists():
                return candidate
        return Path("yolo26m-seg.pt")

    return Path("yolo26m-seg.pt")


def _resolve_imgsz_candidates(imgsz: int | None) -> list[int]:
    if imgsz is not None and imgsz > 0:
        return [max(320, int(imgsz))]
    return list(DEFAULT_IMGSZ_CANDIDATES)


def _train_with_imgsz_fallback(
    model: YOLO,
    *,
    data_yaml: Path,
    epochs: int,
    batch: int,
    device: str | None,
    patience: int,
    project_dir: Path,
    run_name: str,
    imgsz_candidates: list[int],
    cache: str | bool = False,
) -> None:
    last_oom: RuntimeError | None = None
    for imgsz in imgsz_candidates:
        print(f"Training attempt: imgsz={imgsz}, batch={batch}")
        try:
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=device,
                amp=True,
                cache=cache,
                patience=patience,
                workers=0,
                project=str(project_dir),
                name=run_name,
                exist_ok=True,
                resume=False,
                plots=False,
            )
            print(f"Training finished with imgsz={imgsz}")
            return
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            last_oom = exc
            print(f"OOM at imgsz={imgsz}, trying smaller size...")
            continue

    if last_oom is not None:
        raise RuntimeError("Training failed after all OOM fallback attempts") from last_oom
    raise RuntimeError("Training did not produce results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO26m-seg on the custom masks dataset.")
    parser.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--rebuild-dataset", action="store_true", help="Rebuild YOLO export before training.")
    parser.add_argument("--fresh", action="store_true", help="Delete previous run and train from TACO best (or --weights).")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in the run directory.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Training image size. Default: auto (1280 -> 1024 -> 768 -> 640 on OOM).",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Initial checkpoint (default on --fresh: TACO best.pt if present, else yolo26m-seg.pt).",
    )
    parser.add_argument(
        "--run-name",
        default=DEFAULT_RUN_NAME,
        help=f"Ultralytics run name under out-root/runs (default: {DEFAULT_RUN_NAME}).",
    )
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=DEFAULT_CANONICAL_WEIGHTS,
        help=f"Copy best.pt here after training (default: {DEFAULT_CANONICAL_WEIGHTS.name}).",
    )
    parser.add_argument(
        "--cache",
        default="false",
        help="Ultralytics cache mode: false, disk, or ram (default: false for small custom dataset).",
    )
    args = parser.parse_args()

    if args.fresh and args.resume:
        raise ValueError("Use either --fresh or --resume, not both.")

    data_yaml = _prepare_dataset(args.src_root, args.out_root, rebuild=args.rebuild_dataset)
    run_name = str(args.run_name)
    project_dir = args.out_root / "runs"
    run_dir = project_dir / run_name
    last_weights = run_dir / "weights" / "last.pt"
    cache_mode: str | bool = False
    if str(args.cache).lower() not in {"false", "0", "off", "none"}:
        cache_mode = str(args.cache)

    if args.fresh and run_dir.exists():
        print(f"Removing previous run: {run_dir}")
        shutil.rmtree(run_dir)

    if args.resume:
        if not last_weights.exists():
            raise FileNotFoundError(f"Cannot resume: {last_weights} not found")
        print(f"Resuming training from {last_weights}")
        model = YOLO(str(last_weights))
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz or DEFAULT_IMGSZ_CANDIDATES[0],
            batch=args.batch,
            device=args.device,
            amp=True,
            cache=cache_mode,
            patience=args.patience,
            workers=0,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            resume=True,
            plots=False,
        )
    else:
        initial_weights = _resolve_initial_weights(args.weights, fresh=not args.resume)
        print(f"Starting training from {initial_weights}")
        model = YOLO(str(initial_weights))
        _train_with_imgsz_fallback(
            model,
            data_yaml=data_yaml,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            patience=args.patience,
            project_dir=project_dir,
            run_name=run_name,
            imgsz_candidates=_resolve_imgsz_candidates(args.imgsz),
            cache=cache_mode,
        )

    copied = _copy_best_weights(run_dir, Path(args.output_weights))
    if copied is not None:
        print(f"Saved fine-tuned weights to {copied}")
    else:
        print(f"Training finished, but best.pt was not found under {run_dir}")


if __name__ == "__main__":
    main()
