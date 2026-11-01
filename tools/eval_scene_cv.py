"""Vyhodnotenie krížovej validácie po scénach (P24 = úloha P19).

Každý pár dostane IoU od modelu foldu, ktorý jeho scénu pri učení nevidel. Priemer cez
55 párov je potom odhad kvality receptu `p4_mix` na nových miestach — číslo, ktoré nie je
nadhodnotené tréningovými scénami. Porovnáva sa párovo s nasadeným `p4_mix_s0` ohodnoteným
tým istým kódom a filtrami (úloha 5 poľa P24): rozdiel = koľko nasadené číslo dlhuje tomu,
že väčšinu scén videlo.

    python tools/eval_scene_cv.py --results results/cv_eval

Ten istý výpočet pre iný recept (P26, pôvodný model) — iné mená behov a iná referencia:

    python tools/eval_scene_cv.py --results results/cv_eval
        --run-pattern "eval_p26_origcv_fold{k}_s{seed}_old" --reference eval_p26_orig_old
        --out results/cv/scene_cv_orig_old.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
FOLDS = _PROJEKT / "results" / "cv" / "folds.json"

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None


def per_pair_iou(root: Path) -> dict[str, float]:
    """{pair_id: IoU} z posledného metrics.json pod `root`."""
    files = sorted(root.rglob("metrics.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"v {root} nie je metrics.json")
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    out = {}
    for entry in data["methods"][0].get("entries", []):
        iou = (entry.get("pixel_metrics") or {}).get("iou")
        if entry.get("status") != "error" and iou is not None:
            out[str(entry["pair_id"])] = float(iou)
    return out


def folder_of(pair_id: str) -> str:
    return pair_id.split("#", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True,
                        help="priečinok s eval_p24_cv_fold*_mix_s0 a eval_p24_shipped_p4mix0")
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "cv" / "scene_cv.json")
    parser.add_argument("--run-pattern", default="eval_p24_cv_fold{k}_mix_s{seed}",
                        help="meno priečinka behu foldu; {k} = fold, {seed} = sid")
    parser.add_argument("--reference", default="eval_p24_shipped_p4mix0",
                        help="priečinok hotového modelu, s ktorým sa porovnáva párovo")
    parser.add_argument("--fold-seed", action="append", default=[], metavar="K=SID",
                        help="vziať pre fold K beh so sidom SID (napr. 3=1). Len pre fold, ktorého "
                             "tréning sa zrútil — najlepšia epocha <= 15, pravidlo z 21.09.2026")
    args = parser.parse_args()
    seed_of = {int(k): int(v) for k, v in (x.split("=", 1) for x in args.fold_seed)}

    folds = json.loads(FOLDS.read_text(encoding="utf-8"))["folds"]
    shipped = per_pair_iou(args.results / args.reference)
    held_out: dict[str, float] = {}
    fold_of: dict[str, int] = {}
    print(f"{'fold':>4} {'párov':>6} {'IoU nevidené':>13} {'nasadený na nich':>17}")
    print("-" * 44)
    for fold in folds:
        k = fold["fold"]
        ious = per_pair_iou(args.results / args.run_pattern.format(k=k, seed=seed_of.get(k, 0)))
        members = {pid: v for pid, v in ious.items() if folder_of(pid) in set(fold["folders"])}
        for pid, value in members.items():
            held_out[pid] = value
            fold_of[pid] = k
        common = [pid for pid in members if pid in shipped]
        print(f"{k:>4} {len(members):>6} {statistics.mean(members.values()):>13.4f} "
              f"{statistics.mean(shipped[p] for p in common):>17.4f}")

    ids = sorted(set(held_out) & set(shipped))
    a = [held_out[i] for i in ids]
    b = [shipped[i] for i in ids]
    diff = [x - y for x, y in zip(a, b)]
    rng = random.Random(0)
    boots = sorted(statistics.mean(rng.choice(diff) for _ in diff) for _ in range(10000))
    lo, hi = boots[250], boots[9749]
    print(f"\npárov spolu: {len(ids)} (z {len(shipped)} v hodnotení nasadeného)")
    print(f"IoU na nevidených scénach (krížová validácia): {statistics.mean(a):.4f}")
    print(f"nasadený p4_mix_s0 na tých istých pároch:       {statistics.mean(b):.4f}")
    print(f"rozdiel: {statistics.mean(diff):+.4f}  95 % CI [{lo:+.4f}, {hi:+.4f}]")
    report = {"run_pattern": args.run_pattern, "reference": args.reference, "fold_seeds": {str(k): seed_of.get(k, 0) for k in range(len(folds))}, "n": len(ids), "held_out": statistics.mean(a), "shipped": statistics.mean(b),
              "diff": statistics.mean(diff), "ci": [lo, hi], "per_pair": {i: [held_out[i], shipped[i], fold_of[i]] for i in ids}}
    if scipy_stats is not None:
        w = scipy_stats.wilcoxon(a, b)
        worse = sum(d < 0 for d in diff)
        print(f"Wilcoxon p = {w.pvalue:.4g}; na nevidených horšie {worse} z {len(ids)} párov")
        report.update({"wilcoxon_p": float(w.pvalue), "worse": worse})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
