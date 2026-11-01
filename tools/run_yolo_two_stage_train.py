"""Two-stage YOLO26m-seg training: TACO (pretrained) -> custom dataset finetune."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TACO pretrain + custom finetune (single class trash).")
    parser.add_argument(
        "--stage",
        choices=("taco", "custom", "all"),
        default="all",
        help="Run TACO only, custom finetune only, or both sequentially.",
    )
    parser.add_argument("--fresh", action="store_true", help="Delete previous run(s) before each stage.")
    parser.add_argument("--taco-epochs", type=int, default=150)
    parser.add_argument("--custom-epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    python = sys.executable
    taco_cmd = [
        python,
        str(REPO_ROOT / "tools" / "run_yolo_taco_train.py"),
        "--epochs",
        str(args.taco_epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--workers",
        "0",
        "--pretrained",
        "yolo26m-seg.pt",
    ]
    if args.fresh:
        taco_cmd.append("--fresh")
    if args.device:
        taco_cmd.extend(["--device", args.device])

    custom_cmd = [
        python,
        str(REPO_ROOT / "tools" / "run_yolo_dataset_train.py"),
        "--epochs",
        str(args.custom_epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--fresh",
    ]
    if args.device:
        custom_cmd.extend(["--device", args.device])

    if args.stage in {"taco", "all"}:
        _run(taco_cmd)

    if args.stage in {"custom", "all"}:
        _run(custom_cmd)


if __name__ == "__main__":
    main()
