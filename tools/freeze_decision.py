"""Zmrazenie detektora: pravidlo zapísané vopred (26.09.2026), použité mechanicky.

Pravidlo (vast-puzzling-parasol, „Zamrazenie detektora (P22)"), zapísané pred výsledkami:
  1. Konfigurácia sa vyberá podľa priemernej vyváženej presnosti cez všetky jej sidy
     na populácii z fotografií (123 párov, tools/hybrid_population.py).
  2. Nasadená konfigurácia ostáva, ak rozdiel oproti nej nie je preukázaný (Welchov
     t-test priemerov sidov, α = 0.05) — zmena modelu potrebuje dôkaz, remíza patrí
     nasadenému.
  3. Pri zmene sa berie sid najbližší priemeru konfigurácie, nie najlepší: najlepší sid
     na tých istých pároch je výber podľa testu. Očakávaná kvalita = priemer ± sd.
  4. Prahy verdiktu sa pre vybrané váhy kalibrujú konformne (α_prij = α_zam = 0.10);
     váhy fúzie 0.3 / 0.5 / 0.2 sa nemenia.

    python tools/freeze_decision.py results/signals_f26/signals_*_f26.json --incumbent p4mix
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from compare_verdicts import balanced_accuracy, decisions  # noqa: E402
from conformal_review import leave_one_scene_out, load, rates, split_population, thresholds  # noqa: E402
from hybrid_population import load_derived  # noqa: E402

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

ALPHA = 0.10
PREVALENCE = 0.9
# Lenivé `.+?` + posledné číslice pred `_f26`: `p13mixv2_3_f26` má číslicu aj v mene
# konfigurácie, takže vzor „písmená + číslo" by ho nerozpoznal.
_CONFIG = re.compile(r"^(?P<config>.+?)_?(?P<seed>\d+)_(?:f26|fo2)$")


def config_of(name: str) -> tuple[str, str]:
    """`p16full2_f26` → (p16full, 2); `p13mixv2_3_f26` → (p13mixv2, 3)."""
    match = _CONFIG.match(name)
    if not match:
        return name, "?"
    return match.group("config"), match.group("seed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--incumbent", default="p4mix", help="nasadená konfigurácia")
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "freeze" / "freeze_decision.json")
    args = parser.parse_args()

    derived = load_derived()
    runs = {}
    for path in args.paths:
        name = path.stem.removeprefix("signals_")
        predicted, labels, note = decisions(path)
        items, _ = split_population(load(path), derived, "exclude", False)
        runs[name] = {"predicted": predicted, "labels": labels, "items": items, "note": note}

    common = set.intersection(*(set(r["predicted"]) for r in runs.values()))
    ids = sorted(common)
    first = next(iter(runs.values()))
    n_pos = sum(first["labels"][i] == 1 for i in ids)
    print(f"spoločných párov: {len(ids)} (upratovaní {n_pos}, podvrhov {len(ids) - n_pos}); {first['note']}\n")

    rows = []
    print(f"{'beh':<18} {'recall':>7} {'spec':>7} {'vyváž.':>7} {'kontrola retake':>16} {'t_prij':>7} {'t_zam':>7}")
    print("-" * 76)
    for name, run in sorted(runs.items()):
        recall, spec, balanced = balanced_accuracy(run["predicted"], run["labels"], ids)
        items = [it for it in run["items"] if it.id in common]
        dec = leave_one_scene_out(items, ALPHA, ALPHA)
        review = rates(items, dec, PREVALENCE)["review_mix_retake"]
        t_acc, t_rej, _, _ = thresholds(items, ALPHA, ALPHA)
        config, seed = config_of(name)
        rows.append({"run": name, "config": config, "seed": seed, "recall": recall, "spec": spec,
                     "balanced": balanced, "review_retake": review, "t_accept": t_acc, "t_reject": t_rej})
        print(f"{name:<18} {recall:>7.3f} {spec:>7.3f} {balanced:>7.3f} {review:>16.1%} "
              f"{(t_acc if t_acc is not None else float('nan')):>7.3f} "
              f"{(t_rej if t_rej is not None else float('nan')):>7.3f}")

    groups = defaultdict(list)
    for row in rows:
        groups[row["config"]].append(row)
    print(f"\n{'konfigurácia':<14} {'sidov':>5} {'priemer':>8} {'sd':>7} {'rozpätie':>9} {'kontrola':>9}")
    print("-" * 58)
    summary = {}
    for config, members in sorted(groups.items(), key=lambda kv: -statistics.mean(r["balanced"] for r in kv[1])):
        values = [r["balanced"] for r in members]
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[config] = {"n": len(values), "mean": statistics.mean(values), "sd": sd, "values": values,
                           "review": statistics.mean(r["review_retake"] for r in members)}
        print(f"{config:<14} {len(values):>5} {statistics.mean(values):>8.3f} {sd:>7.3f} "
              f"{max(values) - min(values):>9.3f} {summary[config]['review']:>9.1%}")

    incumbent = args.incumbent
    if incumbent not in summary:
        raise SystemExit(f"nasadená konfigurácia `{incumbent}` medzi behmi nie je")
    best = max(summary, key=lambda c: summary[c]["mean"])
    decision = {"incumbent": incumbent, "best_by_mean": best, "switch": False, "tests": {}}
    print(f"\n=== Welch proti nasadenej `{incumbent}` ===")
    for config, info in summary.items():
        if config == incumbent or scipy_stats is None:
            continue
        if info["n"] < 2 or summary[incumbent]["n"] < 2:
            print(f"  {config}: málo sidov na test")
            continue
        test = scipy_stats.ttest_ind(info["values"], summary[incumbent]["values"], equal_var=False)
        delta = info["mean"] - summary[incumbent]["mean"]
        decision["tests"][config] = {"delta": delta, "t": float(test.statistic), "p": float(test.pvalue)}
        print(f"  {config:<12} Δ {delta:+.3f}  t = {test.statistic:.2f}  p = {test.pvalue:.4f}")

    if best != incumbent and decision["tests"].get(best, {}).get("p", 1.0) < 0.05 \
            and decision["tests"][best]["delta"] > 0:
        decision["switch"] = True
    chosen_config = best if decision["switch"] else incumbent
    members = groups[chosen_config]
    mean = summary[chosen_config]["mean"]
    chosen = min(members, key=lambda r: abs(r["balanced"] - mean))
    if not decision["switch"] and any(r["run"].startswith(incumbent) and r["seed"] == "0" for r in members):
        # Bez zmeny ostáva nasadený beh, nie „typický" sid — nasadenie sa nemení vôbec.
        chosen = next(r for r in members if r["seed"] == "0")
    decision.update({"chosen_config": chosen_config, "chosen_run": chosen["run"],
                     "expected_balanced": [mean, summary[chosen_config]["sd"]],
                     "thresholds": {"t_accept": chosen["t_accept"], "t_reject": chosen["t_reject"], "alpha": ALPHA}})

    print(f"\nrozhodnutie: {'ZMENA na ' + chosen_config if decision['switch'] else 'ostáva ' + incumbent} "
          f"(beh {chosen['run']}); očakávaná vyvážená {mean:.3f} ± {summary[chosen_config]['sd']:.3f}")
    print(f"konformné prahy pre {chosen['run']} (α = {ALPHA}): prijať ak skóre > {chosen['t_accept']}, "
          f"zamietnuť ak skóre < {chosen['t_reject']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "summary": summary, "decision": decision},
                                   indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
