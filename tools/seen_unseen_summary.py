"""IoU hotových modelov zvlášť na scénach, ktoré videli pri tréningu, a na ostatných.

Prechádza existujúce `metrics.json` z `tools/eval_cv.py` (žiadna inferencia). Ktoré scény
model videl, určí podľa váh v `provenance` rovnakým pravidlom ako `eval_cv.py --seen-source auto`
(tile-split / fold:K / fold-frames:K / original). Staršie behy majú vo vlastnom JSON príznak
`seen_in_training` z indexu change detection, ktorý pri YOLO26-seg označil všetky páry ako
nevidené (hpc_todo P19) — tu sa preto ignoruje a počíta nanovo.

    python tools/seen_unseen_summary.py results/cv_eval/eval_p33_p4mix0_new \\
        results/cv_eval/eval_p33_p16full0_new --out results/cv/seen_unseen_p33.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cv  # noqa: E402


def summarize(run_dir: Path, pairs_by_id: dict[str, dict]) -> dict:
    metrics_files = sorted(run_dir.rglob("metrics.json"), key=lambda p: p.stat().st_mtime)
    if not metrics_files:
        raise SystemExit(f"v {run_dir} nie je metrics.json")
    data = json.loads(metrics_files[-1].read_text(encoding="utf-8"))
    method = data["methods"][0]
    weights = (method.get("provenance") or {}).get("weights_path") \
        or ((method.get("provenance") or {}).get("env") or {}).get("YOLO26_SEG_WEIGHTS")
    source = eval_cv._resolve_seen_source(method.get("method_id", "yolo26_seg"), "auto", weights)
    is_seen = eval_cv._seen_predicate(source)
    groups: dict[str, list[float]] = {"seen": [], "unseen": []}
    for entry in method.get("entries", []):
        iou = (entry.get("pixel_metrics") or {}).get("iou")
        pair = pairs_by_id.get(str(entry["pair_id"]))
        if entry.get("status") != "ok" or iou is None or pair is None:
            continue
        groups["seen" if is_seen(pair) else "unseen"].append(float(iou))

    def stats(values: list[float]) -> dict:
        return {"n": len(values), "iou": round(statistics.mean(values), 4) if values else None}

    return {"run": run_dir.name, "weights": Path(weights).name if weights else None, "seen_source": source,
            "all": stats(groups["seen"] + groups["unseen"]), "seen": stats(groups["seen"]),
            "unseen": stats(groups["unseen"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=eval_cv.DEFAULT_DATASET_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    pairs, _ = eval_cv.discover_pairs(args.dataset_root)
    pairs_by_id = {str(p["pair_id"]): p for p in pairs}
    rows = [summarize(run, pairs_by_id) for run in args.runs]
    print(f"{'beh':<26} {'váhy':<28} {'zdroj':<14} {'všetky':>12} {'videné':>12} {'nevidené':>12}")
    for r in rows:
        cell = lambda s: f"{s['iou']:.4f} ({s['n']})" if s["iou"] is not None else "—"  # noqa: E731
        print(f"{r['run']:<26} {str(r['weights']):<28} {r['seen_source']:<14} "
              f"{cell(r['all']):>12} {cell(r['seen']):>12} {cell(r['unseen']):>12}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
