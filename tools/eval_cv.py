"""Cross-validation evaluation of any registered method over the annotated pair dataset.

Unified evaluation protocol for the thesis: every method is scored on the same
pairs (AI/Dataset/!masks_for_training), split into K deterministic folds, with
pixel-level segmentation metrics against the ground-truth trash mask, verdict
output and per-pair latency. Results are written as JSON + CSV under
projekt/results/eval_cv/<timestamp>/.

Usage (from projekt/ in the projekt-base env):

    python tools/eval_cv.py --methods yolo26_seg sift_ransac changeformer
    python tools/eval_cv.py --methods all --folds 5 --device auto
    python tools/eval_cv.py --methods yolo26_seg --max-pairs 5   # quick smoke run

Notes:
  - Pairs whose scene the evaluated weights saw in training are flagged
    (`seen_in_training`) and aggregates are reported both with and without them.
    Which scenes count as seen depends on the weights (`--seen-source`, default auto):
      tile-split  tile-trained YOLO26-seg: md5 split of the scene folder, 0.8 train
                  (build_custom_yolo_dataset._scene_split, same ratio as every P-run)
      fold:K      tile scene-CV model of fold K (P24/P27): folders outside the fold's
                  held-out ones (results/cv/folds.json) that fall into the 0.8 train split
      fold-frames:K  whole-image scene-CV model of fold K (P26, original recipe): the same,
                  with the per-image split of that mode (key "<folder>_<before file>", 0.8)
      original    the original yolo26m_seg_custom: results/cv/original_model_train_scenes.json
      cd-index    change-detection models: datasets/custom/cd_pairs_masks_for_training/index.csv
      none        nothing is marked as seen
    Auto picks fold:K for *_cv_fold<K>_*, fold-frames:K for *origcv_fold<K>_*, original for
    yolo26m_seg_custom*, tile-split for other YOLO26-seg weights and cd-index otherwise.
    Before 30.10.2026 every method used cd-index, which marked all 55 pairs as unseen
    for YOLO26-seg (hpc_todo P19).
  - EfficientNet has no mask output; it gets verdict/latency metrics only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

from extract_method_metrics import (  # noqa: E402
    DEFAULT_DATASET_ROOT,
    discover_pairs,
)

try:  # noqa: E402
    from launcher.methods import METHODS, get_method_spec, normalize_method_id
    from launcher.runners import create_runner
except ImportError:  # noqa: E402
    from methods import METHODS, get_method_spec, normalize_method_id
    from runners import create_runner

from api.config import load_config  # noqa: E402
from api.verdict import build_pair_verdict  # noqa: E402

RESULTS_ROOT = _PROJEKT / "results" / "eval_cv"
TRAIN_INDEX_CSV = _PROJEKT / "datasets" / "custom" / "cd_pairs_masks_for_training" / "index.csv"

# Artifact keys that may contain a binary prediction mask, in priority order.
# `fused_change_mask` MUST come first: the fusion methods copy the base method's
# artifacts (`artifacts = dict(cf_result.artifacts)`) and add their own fused
# mask alongside, so reading `change_mask` first scored the *un-fused* base
# output — which is why changeformer_dinov2 looked identical to changeformer.
MASK_ARTIFACT_KEYS = (
    "fused_change_mask",
    "change_mask",
    "before_masks",  # yolo26_seg: colored instance canvas on the "before" image
)


def _fold_of(pair_id: str, folds: int) -> int:
    digest = hashlib.md5(pair_id.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % folds


def _load_training_source_ids() -> set[str]:
    """Folder ids (e.g. '33') whose masks were in the train split of the CD dataset."""
    if not TRAIN_INDEX_CSV.exists():
        return set()
    ids: set[str] = set()
    with TRAIN_INDEX_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("split") or "").strip() == "train":
                source_id = (row.get("source_image_id") or "").strip()
                if source_id:
                    ids.add(source_id)
    return ids


FOLDS_JSON = _PROJEKT / "results" / "cv" / "folds.json"
ORIGINAL_TRAIN_SCENES_JSON = _PROJEKT / "results" / "cv" / "original_model_train_scenes.json"
TILE_TRAIN_RATIO = 0.8
TILE_VAL_RATIO = 0.2
_TILE_FOLD_WEIGHTS_RE = re.compile(r"_cv_fold(\d+)_")
_FRAME_FOLD_WEIGHTS_RE = re.compile(r"origcv_fold(\d+)_")


def _pair_folder(pair_id: str) -> str:
    """Scene folder of a pair id ('44#2' -> '44', '25 easy' -> '25 easy')."""
    return pair_id.split("#", 1)[0]


def _resolve_seen_source(method_id: str, requested: str, weights_path: str | None) -> str:
    if requested != "auto":
        return requested
    name = Path(weights_path).name if weights_path else ""
    if method_id == "yolo26_seg":
        match = _FRAME_FOLD_WEIGHTS_RE.search(name)
        if match:
            return f"fold-frames:{int(match.group(1))}"
        match = _TILE_FOLD_WEIGHTS_RE.search(name)
        if match:
            return f"fold:{int(match.group(1))}"
        if name.startswith("yolo26m_seg_custom"):
            return "original"
        return "tile-split"
    return "cd-index"


def _seen_predicate(source: str):
    """pair dict -> bool for a resolved `--seen-source`."""
    if source == "none":
        return lambda pair: False
    if source == "cd-index":
        train_ids = _load_training_source_ids()
        return lambda pair: _pair_source_id(str(pair["pair_id"])) in train_ids
    if source == "original":
        folders = set(json.loads(ORIGINAL_TRAIN_SCENES_JSON.read_text(encoding="utf-8"))["folders"])
        return lambda pair: _pair_folder(str(pair["pair_id"])) in folders
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_custom_yolo_dataset import _deterministic_split, _scene_split  # noqa: E402

    def in_tile_train(pair) -> bool:
        return _scene_split(_pair_folder(str(pair["pair_id"])), TILE_TRAIN_RATIO, TILE_VAL_RATIO)[0] == "train"

    def in_frame_train(pair) -> bool:
        # Whole-image mode (P26, original recipe): split per image, key "<folder>_<before file>".
        key = f"{_pair_folder(str(pair['pair_id']))}_{Path(pair['before_path']).name}"
        return _deterministic_split(key, 0.8, 0.1) == "train"

    if source == "tile-split":
        return in_tile_train
    if source.startswith(("fold:", "fold-frames:")):
        # Fold models split the remaining scenes by the same rule as the full models
        # (p24/p27: tiles 0.8 / 0.2, p26: whole images 0.8 / 0.1 / 0.1), so a scene outside
        # the fold that fell into their validation split was not trained on.
        kind, k = source.split(":", 1)
        folds = json.loads(FOLDS_JSON.read_text(encoding="utf-8"))["folds"]
        held_out = set(next(f for f in folds if f["fold"] == int(k))["folders"])
        in_train = in_frame_train if kind == "fold-frames" else in_tile_train
        return lambda pair: _pair_folder(str(pair["pair_id"])) not in held_out and in_train(pair)
    raise ValueError(f"unknown --seen-source: {source}")


def _pair_source_id(pair_id: str) -> str:
    """Extract the numeric folder id from names like '33', '25 easy'."""
    match = re.match(r"\s*(\d+)", pair_id)
    return match.group(1) if match else pair_id.strip()


# Masku zapisuje ten istý beh, ktorý ju teraz číta. Na sieťovom FS klastra (Lustre)
# zápis nie je vždy viditeľný hneď nasledujúcemu čítaniu: pozorované boli "libpng error: bad adaptive
# filter value" a "Read Error", po ktorých pár ticho vypadol z priemeru
# (n=51 namiesto 52 medzi rovnakými behmi). Krátke zopakovanie uzatvára race.
_MASK_READ_RETRIES = 3
_MASK_READ_BACKOFF_S = 0.25


def _load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    mask = None
    for attempt in range(_MASK_READ_RETRIES):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            break
        if attempt + 1 < _MASK_READ_RETRIES:
            sleep(_MASK_READ_BACKOFF_S * (attempt + 1))
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[..., 0]
    h, w = shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _extract_predicted_mask(result, gt_shape: tuple[int, int]) -> tuple[np.ndarray | None, str | None, str]:
    """Maska, kľúč artefaktu a DÔVOD zlyhania.

    Dôvod je povinný: "metóda nevydala masku" a "súbor masky sa neprečítal" —
    sú rôzne udalosti, a v priemernom IoU vyzerali rovnako (pár jednoducho zmizol).
    Bez rozlíšenia sa nedá pochopiť, či klesla kvalita, alebo sa stratilo meranie.
    """
    saw_path = False
    unreadable: list[str] = []
    for key in MASK_ARTIFACT_KEYS:
        path = result.artifacts.get(key)
        if path is None:
            continue
        path = Path(path)
        if not path.exists():
            unreadable.append("%s: súbor neexistuje" % key)
            continue
        saw_path = True
        mask = _load_mask(path, gt_shape)
        if mask is not None:
            return mask, key, "ok"
        unreadable.append("%s: nečitateľné (%s)" % (key, path.name))
    if unreadable:
        return None, None, "; ".join(unreadable)
    return None, None, ("artefakt masky nebol deklarovaný" if not saw_path else "neznáme")


def _pixel_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    inter = float(np.count_nonzero(gt & pred))
    gt_px = float(np.count_nonzero(gt))
    pred_px = float(np.count_nonzero(pred))
    union = gt_px + pred_px - inter
    precision = inter / pred_px if pred_px else 0.0
    recall = inter / gt_px if gt_px else 0.0
    iou = inter / union if union else 0.0
    dice = (2.0 * inter) / (gt_px + pred_px) if (gt_px + pred_px) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "gt_pixels": gt_px,
        "pred_pixels": pred_px,
    }


def _mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(statistics.fmean(values), 4),
        "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def _aggregate(entries: list[dict[str, Any]], folds: int) -> dict[str, Any]:
    ok = [e for e in entries if e["status"] == "ok"]
    metric_names = ("iou", "dice", "precision", "recall", "f1")

    def _collect(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in metric_names:
            values = [e["pixel_metrics"][name] for e in subset if e.get("pixel_metrics")]
            out[name] = _mean_std(values)
        out["latency_ms"] = _mean_std([e["latency_ms"] for e in subset])
        out["verdicts"] = {}
        for e in subset:
            v = e.get("verdict")
            if v:
                out["verdicts"][v] = out["verdicts"].get(v, 0) + 1
        return out

    per_fold = {}
    fold_iou_means: list[float] = []
    for fold in range(folds):
        subset = [e for e in ok if e["fold"] == fold]
        agg = _collect(subset)
        per_fold[str(fold)] = agg
        if agg["iou"]["mean"] is not None:
            fold_iou_means.append(agg["iou"]["mean"])

    return {
        "pairs_total": len(entries),
        "pairs_ok": len(ok),
        "pairs_error": len(entries) - len(ok),
        "overall": _collect(ok),
        "overall_unseen_only": _collect([e for e in ok if not e["seen_in_training"]]),
        "overall_seen_only": _collect([e for e in ok if e["seen_in_training"]]),
        "iou_across_folds": _mean_std(fold_iou_means),
        "per_fold": per_fold,
    }


# Váhy metód sa dosadzujú premennými prostredia (YOLO26_SEG_WEIGHTS,
# CHANGEFORMER_WEIGHTS, SIAMESE_UNET_WEIGHTS), preto podľa samotného súboru
# výsledku sa predtým nedalo povedať, aký checkpoint ho vyprodukoval. Pre prácu,
# kde sa porovnávajú desiatky behov, je to diera: čísla bez pôvodu sú neoveriteľné.
_WEIGHTS_ENV_VARS = (
    "YOLO26_SEG_WEIGHTS",
    "CHANGEFORMER_WEIGHTS",
    "SIAMESE_UNET_WEIGHTS",
    "EFFICIENTNET_CLS_WEIGHTS",
)


def _runner_provenance(runner) -> dict[str, Any]:
    """Čo presne je načítané: cesta k váham plus relevantné premenné prostredia."""
    weights = getattr(runner, "weights_path", None)
    out: dict[str, Any] = {"weights_path": str(weights) if weights else None}
    env = {name: os.environ[name] for name in _WEIGHTS_ENV_VARS if os.environ.get(name)}
    if env:
        out["env"] = env
    return out


def evaluate_method(
    method_id: str,
    pairs: list[dict[str, Any]],
    folds: int,
    device: str,
    seen_source: str,
    api_config,
) -> dict[str, Any]:
    spec = get_method_spec(method_id)
    runner = create_runner(method_id, device=device)
    provenance = _runner_provenance(runner)
    if provenance.get("weights_path"):
        print(f"  weights: {provenance['weights_path']}", flush=True)
    resolved_seen = _resolve_seen_source(method_id, seen_source, provenance.get("weights_path"))
    provenance["seen_source"] = resolved_seen
    is_seen = _seen_predicate(resolved_seen)
    print(f"  seen_in_training from: {resolved_seen} "
          f"({sum(is_seen(p) for p in pairs)} of {len(pairs)} pairs seen)", flush=True)
    entries: list[dict[str, Any]] = []

    for index, pair in enumerate(pairs, start=1):
        pair_id = str(pair["pair_id"])
        before_path = Path(pair["before_path"])
        after_path = Path(pair["after_path"])
        gt_path = Path(pair["ground_truth_mask_path"])
        fold = _fold_of(pair_id, folds)
        seen = is_seen(pair)

        entry: dict[str, Any] = {
            "pair_id": pair_id,
            "fold": fold,
            "seen_in_training": seen,
            "status": "ok",
        }

        before_img = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
        if before_img is None:
            entry.update({"status": "error", "error": f"unreadable before image: {before_path}"})
            entries.append(entry)
            continue
        gt = _load_mask(gt_path, before_img.shape[:2])
        if gt is None:
            entry.update({"status": "error", "error": f"unreadable mask: {gt_path}"})
            entries.append(entry)
            continue

        try:
            start = perf_counter()
            result = runner.analyze(before_path, after_path)
            latency_ms = (perf_counter() - start) * 1000.0

            pred, mask_source, mask_status = _extract_predicted_mask(result, before_img.shape[:2])
            pixel_metrics = _pixel_metrics(gt, pred) if pred is not None else None
            if pixel_metrics is None:
                entry["mask_status"] = mask_status

            verdict_response = build_pair_verdict(result, api_config, pair_index=0)
            entry.update(
                {
                    "latency_ms": round(latency_ms, 1),
                    "pixel_metrics": pixel_metrics,
                    "mask_source": mask_source,
                    "verdict": verdict_response.verdict,
                    "score": verdict_response.score,
                }
            )
        except Exception as exc:  # keep going: one broken pair must not kill the run
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})

        entries.append(entry)
        pm = entry.get("pixel_metrics")
        iou_text = f"IoU={pm['iou']:.3f}" if pm else f"IoU=n/a [{entry.get('mask_status', '-')}]"
        print(
            f"  [{index}/{len(pairs)}] {pair_id:>12} fold={fold} {iou_text} "
            f"verdict={entry.get('verdict', '-')} {entry.get('latency_ms', 0):.0f}ms"
            + (" (seen in training)" if seen else ""),
            flush=True,
        )

    return {
        "method_id": method_id,
        "method_label": spec.label,
        "provenance": provenance,
        "aggregates": _aggregate(entries, folds),
        "entries": entries,
    }


def _write_summary_csv(path: Path, methods_payload: list[dict[str, Any]]) -> None:
    fieldnames = [
        "method_id", "scope", "n",
        "iou_mean", "iou_std", "dice_mean", "f1_mean",
        "precision_mean", "recall_mean", "latency_ms_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for payload in methods_payload:
            for scope_key, scope_label in (
                ("overall", "all"),
                ("overall_unseen_only", "unseen"),
                ("overall_seen_only", "seen"),
            ):
                agg = payload["aggregates"][scope_key]
                writer.writerow(
                    {
                        "method_id": payload["method_id"],
                        "scope": scope_label,
                        "n": agg["iou"]["n"],
                        "iou_mean": agg["iou"]["mean"],
                        "iou_std": agg["iou"]["std"],
                        "dice_mean": agg["dice"]["mean"],
                        "f1_mean": agg["f1"]["mean"],
                        "precision_mean": agg["precision"]["mean"],
                        "recall_mean": agg["recall"]["mean"],
                        "latency_ms_mean": agg["latency_ms"]["mean"],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validation evaluation of registered methods")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help=f"Method ids or 'all'. Available: {', '.join(METHODS)}",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-pairs", type=int, default=None, help="Limit pairs (smoke runs)")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--seen-source", default="auto",
                        help="auto | tile-split | fold:K | fold-frames:K | original | cd-index | none (see module docstring)")
    args = parser.parse_args()

    method_ids = list(METHODS) if "all" in args.methods else [normalize_method_id(m) for m in args.methods]
    for method_id in method_ids:
        if method_id not in METHODS:
            raise SystemExit(f"Unknown method: {method_id}. Available: {', '.join(METHODS)}")

    pairs, skipped = discover_pairs(args.dataset_root)
    if not pairs:
        raise SystemExit(f"No annotated pairs found under {args.dataset_root}")
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]

    api_config = load_config()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_root / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pairs: {len(pairs)} (skipped folders: {len(skipped)}), folds: {args.folds}")
    print(f"Methods: {', '.join(method_ids)}")
    print(f"Output: {out_dir}")

    methods_payload: list[dict[str, Any]] = []
    for method_id in method_ids:
        print(f"\n=== {method_id} ===", flush=True)
        try:
            payload = evaluate_method(method_id, pairs, args.folds, args.device, args.seen_source, api_config)
        except Exception as exc:
            print(f"  method failed to initialize: {type(exc).__name__}: {exc}")
            payload = {
                "method_id": method_id,
                "method_label": method_id,
                "init_error": f"{type(exc).__name__}: {exc}",
                "aggregates": None,
                "entries": [],
            }
        methods_payload.append(payload)

        # Save progress after every method so long runs can be interrupted safely.
        result = {
            "generated_at": timestamp,
            "dataset_root": str(args.dataset_root),
            "folds": args.folds,
            "device": args.device,
            "pair_count": len(pairs),
            "skipped_folders": skipped,
            "methods": methods_payload,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _write_summary_csv(out_dir / "summary.csv", [p for p in methods_payload if p.get("aggregates")])

    latest = args.out_root / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "summary.csv"):
        source = out_dir / name
        if source.exists():
            (latest / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    print("\nSummary (all pairs):")
    for payload in methods_payload:
        agg = payload.get("aggregates")
        if not agg:
            print(f"  {payload['method_id']:>22}: INIT ERROR {payload.get('init_error', '')}")
            continue
        iou = agg["overall"]["iou"]
        unseen_iou = agg["overall_unseen_only"]["iou"]
        lat = agg["overall"]["latency_ms"]
        iou_txt = f"IoU {iou['mean']}±{iou['std']} (n={iou['n']})" if iou["mean"] is not None else "IoU n/a"
        unseen_txt = f", unseen IoU {unseen_iou['mean']} (n={unseen_iou['n']})" if unseen_iou["mean"] is not None else ""
        lat_txt = f", {lat['mean']:.0f}ms/pair" if lat["mean"] is not None else ""
        print(f"  {payload['method_id']:>22}: {iou_txt}{unseen_txt}{lat_txt}")

        # Počet párov v priemere sa musí zhodovať s počtom nájdených párov. Nezhoda
        # predtým prešla bez povšimnutia a robila behy navzájom neporovnateľnými:
        # priemer cez 51 párov a cez 52 sú rôzne čísla pri rovnakých váhach.
        missing = [e for e in payload.get("entries", []) if not e.get("pixel_metrics")]
        if missing:
            print(f"  {'':>22}  POZOR: bez masky {len(missing)} z {len(pairs)} párov — "
                  f"priemer nie je spočítaný zo všetkých")
            for e in missing[:5]:
                reason = e.get("mask_status") or e.get("error") or "dôvod nezaznamenaný"
                print(f"  {'':>22}    {e['pair_id']}: {reason}")

    print(f"\nSaved to {out_dir} (and {latest})")


if __name__ == "__main__":
    main()
