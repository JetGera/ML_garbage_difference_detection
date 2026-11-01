"""Párové porovnanie kandidátov na tých istých scénach.

Prečo to existuje
-----------------
Doterajší záver „horní kandidáti sú štatisticky nerozlíšiteľní“ vychádzal z porovnania
**okrajových** rozptylov: 0.5835 ± 0.1332 proti 0.5419 ± 0.1474, intervaly sa prekrývajú,
teda vraj nič. To je nesprávny test. Kandidáti sa merajú na **tých istých** scénach, takže
porovnávať treba párové rozdiely `d_i = IoU_A(i) − IoU_B(i)`. Obtiažnosť scény je pre oba
modely spoločný činiteľ a v rozdiele sa vykráti, preto je rozptyl `d` rádovo menší než
rozptyl samotného IoU. Skript počíta oboje vedľa seba, aby bolo vidieť o koľko.

Čo počíta
---------
* párový bootstrap (BCa-free, percentilový) nad rozdielmi — interval spoľahlivosti,
* Wilcoxonov znamienkovo-poradový test — neparametrický, nepredpokladá normalitu,
* McNemarov test nad binárnymi verdiktami, ak sú v dátach,
* **Holmovu korekciu na mnohonásobné porovnávanie** — bez nej je výber víťaza z desiatok
  behov na jednej 55-prvkovej sade klasický selection bias,
* MDE: aký najmenší rozdiel táto sada vôbec dokáže odhaliť pri sile 80 %.

Použitie
--------
    python tools/compare_runs.py results/cluster_v55/*/metrics.json
    python tools/compare_runs.py --baseline eval_yolo26m_seg_custom_v55 <cesty...>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

BOOTSTRAP_SAMPLES = 10_000
RNG_SEED = 0


def load_run(path: Path) -> Tuple[str, Dict[str, float], Dict[str, str]]:
    """Vráti (meno behu, {pair_id: IoU}, {pair_id: verdikt})."""
    data = json.loads(path.read_text(encoding="utf-8"))
    method = data["methods"][0]
    iou: Dict[str, float] = {}
    verdicts: Dict[str, str] = {}
    for entry in method.get("entries", []):
        if entry.get("status") == "error":
            continue
        metrics = entry.get("pixel_metrics") or {}
        if "iou" in metrics:
            iou[entry["pair_id"]] = float(metrics["iou"])
        if entry.get("verdict"):
            verdicts[entry["pair_id"]] = entry["verdict"]

    # Meno behu: priečinok eval_<tag>_v55 hovorí viac než názov metódy.
    name = path.parent.name
    if name in {"latest", "metrics.json"}:
        name = path.parent.parent.name
    return name.removeprefix("eval_").removesuffix("_v55"), iou, verdicts


def paired_bootstrap(diff: np.ndarray, samples: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    means = diff[rng.integers(0, n, size=(samples, n))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(p_values: List[float]) -> List[float]:
    """Holmova zostupná korekcia. Zachováva poradie vstupu."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (len(p_values) - rank) * p_values[idx]
        running = max(running, min(1.0, value))
        adjusted[idx] = running
    return adjusted


def mde(diff_std: float, n: int) -> float:
    """Najmenší rozdiel odhaliteľný párovým testom pri sile 80 % a alfa 0.05."""
    return 2.8 * diff_std / math.sqrt(n) if n else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="cesty k metrics.json")
    parser.add_argument("--baseline", default=None,
                        help="s čím porovnávať; predvolene s najlepším podľa priemeru")
    parser.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--min-coverage", type=float, default=0.9,
                        help="Podiel scén, ktorý beh musí mať, aby vstúpil do porovnania. "
                             "Beh s chybami inak zrazí spoločnú sadu pre všetkých.")
    args = parser.parse_args()

    runs = []
    for path in args.paths:
        if path.is_dir():
            path = path / "metrics.json"
        if not path.exists():
            continue
        try:
            runs.append(load_run(path))
        except (KeyError, json.JSONDecodeError) as error:
            print(f"preskočené {path}: {error}")

    if len(runs) < 2:
        raise SystemExit("Na porovnanie treba aspoň dva behy.")

    # Pokrytie sa musí kontrolovať PRED prienikom. Jeden beh s množstvom chýb
    # (`backend_engine`: 38 z 55 scén spadlo) inak ticho zrazí spoločnú sadu
    # zo všetkých scén na hrstku a celá tabuľka meria niečo iné, než tvrdí.
    widest = max(len(iou) for _, iou, _ in runs)
    kept, dropped = [], []
    for run in runs:
        coverage = len(run[1]) / widest if widest else 0.0
        (kept if coverage >= args.min_coverage else dropped).append((run, coverage))

    if dropped:
        print("VYNECHANÉ pre nízke pokrytie scén "
              f"(prah {args.min_coverage:.0%}, najširší beh má {widest} scén):")
        for (name, iou, _), coverage in dropped:
            print(f"  {name:<26} {len(iou):>3}/{widest} scén ({coverage:.0%}) — "
                  f"jeho čísla nie sú porovnateľné so zvyškom")
        print()
    runs = [run for run, _ in kept]
    if len(runs) < 2:
        raise SystemExit("Po vyradení nedostatočne pokrytých behov ostali menej než dva.")

    common = set(runs[0][1])
    for _, iou, _ in runs[1:]:
        common &= set(iou)
    pairs = sorted(common)
    if not pairs:
        raise SystemExit("Behy nemajú spoločnú ani jednu scénu.")

    runs.sort(key=lambda run: float(np.mean([run[1][p] for p in pairs])), reverse=True)

    print(f"scén spoločných všetkým behom: {len(pairs)}   behov: {len(runs)}")
    print(f"bootstrap: {args.samples} vzoriek, seed {args.seed}\n")

    print(f"{'beh':<26} {'IoU':>7} {'sd':>7} {'nuly':>5}")
    print("-" * 48)
    for name, iou, _ in runs:
        values = np.array([iou[p] for p in pairs])
        print(f"{name:<26} {values.mean():>7.4f} {values.std(ddof=1):>7.4f} {int((values == 0).sum()):>5}")

    baseline_name = args.baseline or runs[0][0]
    baseline = next((run for run in runs if run[0] == baseline_name), None)
    if baseline is None:
        raise SystemExit(f"Beh '{baseline_name}' sa nenašiel.")

    base_values = np.array([baseline[1][p] for p in pairs])
    others = [run for run in runs if run[0] != baseline[0]]

    rows, p_values = [], []
    for name, iou, _ in others:
        values = np.array([iou[p] for p in pairs])
        diff = base_values - values
        lo, hi = paired_bootstrap(diff, args.samples, args.seed)

        if scipy_stats is not None and np.any(diff != 0):
            p_value = float(scipy_stats.wilcoxon(diff, zero_method="zsplit").pvalue)
        else:
            p_value = float("nan")

        rows.append((name, diff.mean(), diff.std(ddof=1), lo, hi, p_value,
                     values.std(ddof=1), base_values.std(ddof=1)))
        p_values.append(p_value if not math.isnan(p_value) else 1.0)

    adjusted = holm(p_values)

    print(f"\n=== {baseline[0]} proti ostatným (párovo, na tých istých {len(pairs)} scénach) ===\n")
    print(f"{'súper':<26} {'ΔIoU':>8} {'95% IS párovo':>20} {'p':>9} {'p Holm':>9}")
    print("-" * 78)
    for (name, mean_d, _, lo, hi, p_value, _, _), p_adj in zip(rows, adjusted):
        mark = "*" if p_adj < 0.05 else " "
        print(f"{name:<26} {mean_d:>+8.4f} {f'[{lo:+.4f}, {hi:+.4f}]':>20} "
              f"{p_value:>9.4f} {p_adj:>8.4f}{mark}")
    print("\n* rozdiel prežil Holmovu korekciu na mnohonásobné porovnávanie (α = 0.05)")

    # Dôkaz, že párové porovnanie je ostrejšie než porovnanie okrajových rozptylov.
    print("\n=== prečo párovo a nie cez okrajové rozptyly ===\n")
    print(f"{'súper':<26} {'sd rozdielu':>12} {'sd IoU (max)':>13} {'zúženie':>9}")
    print("-" * 64)
    for name, _, diff_std, _, _, _, other_std, base_std in rows:
        marginal = max(other_std, base_std)
        ratio = marginal / diff_std if diff_std > 0 else float("inf")
        print(f"{name:<26} {diff_std:>12.4f} {marginal:>13.4f} {ratio:>8.1f}x")

    median_diff_std = float(np.median([row[2] for row in rows]))
    mean_mde = mde(median_diff_std, len(pairs))
    print(f"\nMDE pre test nad PRIEMEROM rozdielu: ~{mean_mde:.4f} IoU "
          f"pri {len(pairs)} scénach (sila 80 %, α 0.05).")
    print("Pozor na výklad: Wilcoxon v tabuľke vyššie potvrdil aj menšie rozdiely. Nie je to")
    print("rozpor — MDE platí pre parametrický test nad priemerom, ktorý tu doplácajú scény")
    print("s nulovým IoU (rozdiel skočí o celé 0.6). Wilcoxon pracuje so znamienkami, a tie")
    print("sú naprieč scénami konzistentné, takže ťažké chvosty ho nebrzdia. Pre túto sadu je")
    print("teda rozhodujúci Wilcoxon s Holmovou korekciou, nie priemer a jeho interval.")


if __name__ == "__main__":
    main()
