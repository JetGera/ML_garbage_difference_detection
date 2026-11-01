"""Benchmark script for YOLO26-seg inference.

Runs inference on before/after image pairs and reports per-image timing,
tile count, and instance count. Compares default vs dense profiles.

Usage:
    python tools/benchmark_yolo26_inference.py --pairs before1.jpg:after1.jpg [before2.jpg:after2.jpg ...]
    python tools/benchmark_yolo26_inference.py --dir results/test_pairs/
    python tools/benchmark_yolo26_inference.py --dir results/test_pairs/ --profile dense
    python tools/benchmark_yolo26_inference.py --pairs a.jpg:b.jpg --profile both
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

os_env_patch = __import__("os")
os_env_patch.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def _collect_pairs(args) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    if args.pairs:
        for spec in args.pairs:
            parts = spec.split(":", 1)
            if len(parts) != 2:
                print(f"  [WARN] Skipping invalid pair spec (expected before:after): {spec}")
                continue
            pairs.append((Path(parts[0]), Path(parts[1])))
    if args.dir:
        d = Path(args.dir)
        images = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")) + sorted(d.glob("*.jpeg"))
        images = sorted(set(images))
        if len(images) >= 2:
            for i in range(0, len(images) - 1, 2):
                pairs.append((images[i], images[i + 1]))
        else:
            print(f"  [WARN] Not enough images in {d} to form pairs (found {len(images)})")
    return pairs


def _run_profile(
    model,
    device: str,
    class_ids,
    before_img: np.ndarray,
    after_img: np.ndarray,
    profile: str,
    verbose: bool,
) -> dict:
    from launcher.method_scripts.yolo26_seg.config import get_effective_config
    from launcher.method_scripts.yolo26_seg.inference import run_predict
    from launcher.method_scripts.yolo26_seg.postprocess import InstancePostprocessor

    cfg = get_effective_config(profile)
    postprocessor = InstancePostprocessor(cfg)
    results = {}

    for label, image in (("before", before_img), ("after", after_img)):
        t0 = time.perf_counter()
        raw_result, infer_ms, tile_count = run_predict(model, image, device, class_ids, cfg)
        post_result = postprocessor.run(raw_result, image.shape[:2])
        total_ms = (time.perf_counter() - t0) * 1000.0

        instance_count = int(post_result.boxes.xyxy.shape[0])
        mask_area = int(np.count_nonzero(np.any(post_result.masks.data, axis=0))) if post_result.masks.data.size else 0
        image_area = image.shape[0] * image.shape[1]

        results[label] = {
            "inference_ms": round(infer_ms, 1),
            "total_ms": round(total_ms, 1),
            "tile_count": tile_count,
            "instance_count": instance_count,
            "mask_area_px": mask_area,
            "mask_frac": round(mask_area / max(image_area, 1), 5),
            "image_shape": f"{image.shape[1]}x{image.shape[0]}",
        }
        if verbose:
            r = results[label]
            print(
                f"    [{label}] tiles={r['tile_count']}  infer={r['inference_ms']:.0f}ms"
                f"  total={r['total_ms']:.0f}ms  instances={r['instance_count']}"
                f"  mask_frac={r['mask_frac']:.4f}"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLO26-seg inference")
    parser.add_argument("--pairs", nargs="+", metavar="BEFORE:AFTER", help="Image pairs as before:after")
    parser.add_argument("--dir", metavar="DIR", help="Directory with images (paired by sort order)")
    parser.add_argument("--profile", choices=["default", "dense", "both"], default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weights", metavar="PATH", help="Model weights path")
    parser.add_argument("--out", metavar="FILE", help="Write JSON results to this file")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    if not args.pairs and not args.dir:
        parser.print_help()
        sys.exit(0)

    pairs = _collect_pairs(args)
    if not pairs:
        print("[ERROR] No valid pairs found.")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed in the active environment.")
        sys.exit(1)

    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    from launcher.method_scripts.yolo26_seg.config import YOLO26_SEG_CONFIG

    device = args.device
    if device == "auto":
        device = "cuda" if cuda_available else "cpu"

    weights = args.weights or str(YOLO26_SEG_CONFIG.get("weights_path", YOLO26_SEG_CONFIG["model_name"]))
    print(f"\nYOLO26-seg inference benchmark")
    print(f"  Device  : {device}  (CUDA available: {cuda_available})")
    print(f"  Weights : {weights}")
    print(f"  Pairs   : {len(pairs)}")
    print(f"  Profile : {args.profile}\n")

    model = YOLO(str(weights))
    class_ids = None

    profiles = ["default", "dense"] if args.profile == "both" else [args.profile]
    all_results: list[dict] = []

    for pair_idx, (before_path, after_path) in enumerate(pairs):
        print(f"Pair {pair_idx + 1}/{len(pairs)}: {before_path.name} / {after_path.name}")
        try:
            before_img = _load_image(before_path)
            after_img = _load_image(after_path)
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")
            continue

        pair_result: dict = {
            "pair": f"{before_path.name}:{after_path.name}",
            "before_path": str(before_path),
            "after_path": str(after_path),
        }

        for profile in profiles:
            if args.verbose:
                print(f"  Profile: {profile}")
            try:
                profile_result = _run_profile(
                    model, device, class_ids, before_img, after_img, profile, args.verbose
                )
                pair_result[profile] = profile_result
            except Exception as exc:
                print(f"  [ERROR] profile={profile}: {exc}")
                pair_result[profile] = {"error": str(exc)}

        all_results.append(pair_result)

    # Summary
    print("\n--- Summary ---")
    for result in all_results:
        print(f"\n{result['pair']}")
        for profile in profiles:
            if profile not in result or "error" in result[profile]:
                print(f"  {profile}: ERROR")
                continue
            before_r = result[profile].get("before", {})
            after_r = result[profile].get("after", {})
            total_ms = before_r.get("total_ms", 0) + after_r.get("total_ms", 0)
            instances = before_r.get("instance_count", 0) + after_r.get("instance_count", 0)
            tiles = before_r.get("tile_count", 0) + after_r.get("tile_count", 0)
            print(
                f"  {profile:8s}: total={total_ms:.0f}ms  tiles={tiles}"
                f"  instances={instances}"
                f"  before_mask={before_r.get('mask_frac', 0):.4f}"
                f"  after_mask={after_r.get('mask_frac', 0):.4f}"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
