"""Train YOLO26m-seg on TACO (single class: trash) from Ultralytics pretrained weights."""
from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

try:
	from launcher.method_scripts.yolo26_seg import Yolo26SegRunner
except ImportError:
	from method_scripts.yolo26_seg import Yolo26SegRunner

DEFAULT_PROJECT_NAME = "yolo26m_seg_taco"
DEFAULT_RUN_DIR = REPO_ROOT / "datasets" / "TACO" / "yolo_seg" / "runs" / DEFAULT_PROJECT_NAME
DEFAULT_CANONICAL_WEIGHTS = REPO_ROOT / "weights" / "yolo26m_seg_taco_best.pt"


def _copy_best_weights(run_dir: Path, dest: Path) -> Path | None:
	best_weight = run_dir / "weights" / "best.pt"
	if not best_weight.exists():
		return None
	dest.parent.mkdir(parents=True, exist_ok=True)
	shutil.copy2(best_weight, dest)
	return dest


def main() -> None:
	parser = argparse.ArgumentParser(description="Train YOLO26m-seg on TACO (single class trash).")
	parser.add_argument("--fresh", action="store_true", help="Delete previous TACO run before training.")
	parser.add_argument("--resume", action="store_true", help="Resume from last.pt in the TACO run directory.")
	parser.add_argument("--epochs", type=int, default=150)
	parser.add_argument("--imgsz", type=int, default=1280)
	parser.add_argument("--batch", type=int, default=1)
	parser.add_argument("--patience", type=int, default=50)
	parser.add_argument("--workers", type=int, default=0)
	parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu.")
	parser.add_argument("--project-name", default=DEFAULT_PROJECT_NAME)
	parser.add_argument(
		"--pretrained",
		default="yolo26m-seg.pt",
		help="Ultralytics checkpoint to start from (default: yolo26m-seg.pt).",
	)
	args = parser.parse_args()

	if args.fresh and args.resume:
		raise ValueError("Use either --fresh or --resume, not both.")

	run_dir = REPO_ROOT / "datasets" / "TACO" / "yolo_seg" / "runs" / args.project_name
	if args.fresh and run_dir.exists():
		print(f"Removing previous run: {run_dir}")
		shutil.rmtree(run_dir)

	runner = Yolo26SegRunner(
		method_id="yolo26_seg",
		device="auto",
		force_cpu=False,
		model_name=str(args.pretrained),
		prepare_taco_export=True,
	)

	print(
		f"Starting TACO training: pretrained={args.pretrained}, "
		f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
		f"single_class=trash"
	)
	try:
		result = runner.train_on_taco(
			epochs=args.epochs,
			batch=args.batch,
			imgsz=args.imgsz,
			device=args.device,
			patience=args.patience,
			workers=args.workers,
			cache="False",
			amp=True,
			optimizer=None,
			lr0=None,
			weight_decay=None,
			allow_oom_fallback=True,
			from_pretrained=not args.resume,
			initial_weights=(run_dir / "weights" / "last.pt") if args.resume else None,
			resume=args.resume,
			project_name=args.project_name,
		)
		print("Training finished. Result summary:")
		print(result)

		copied = _copy_best_weights(run_dir, DEFAULT_CANONICAL_WEIGHTS)
		if copied is not None:
			print(f"Saved canonical TACO weights to {copied}")
		else:
			print(f"Warning: best.pt not found under {run_dir}")
	except Exception:
		print("Training failed with exception:\n")
		traceback.print_exc()
		raise SystemExit(1)


if __name__ == "__main__":
	main()
