"""Zhrnutie behov po skupinách sidov: priemer a — hlavne — ROZPTYL.

Prečo rozptyl, a nie priemer
----------------------------
Externé dáta (DWSD) priemer neposunuli, ale rozptyl medzi sidmi stlačili z 0.0744 na
0.0070, teda ×10. To je pre prácu silnejší výsledok než zlepšenie priemeru: znamená,
že výsledný model nezávisí od šťastného sidu.

POZOR (doplnené 21.09.2026): to ×10 bolo namerané na DVOCH sidoch a pri štyroch
neobstálo — tá istá myšlienka na opravených dátach dala rozptyl 0.077, nie 0.007.
Motivácia skriptu tým nepadá, naopak: práve preto sa rozptyl musí počítať zo štyroch
sidov a nie z dvoch. Ale ako príklad úspechu sa toto číslo už uvádzať nesmie. Pri výbere veľkosti modelu sa poradie pri
dvoch sidoch otočilo oproti štyrom, takže jednotlivý beh tu nehovorí nič.

Skript zoberie `eval_*` výstupy, zoskupí ich podľa mena bez sufixu `_s<N>` a vypíše
priemer, rozptyl a rozpätie. F-test porovná rozptyl každej skupiny s kontrolnou.

    python tools/summarize_seeds.py results/cluster_v55/eval_p10_synth*/metrics.json \\
        --control p10_synth0
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

SEED_SUFFIX = re.compile(r"_s\d+$")


def run_iou(path: Path) -> tuple[str, float, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    method = data["methods"][0]
    values = [
        e["pixel_metrics"]["iou"]
        for e in method.get("entries", [])
        if e.get("status") != "error" and (e.get("pixel_metrics") or {}).get("iou") is not None
    ]
    name = path.parent.name
    if name in {"latest", "metrics.json"}:
        name = path.parent.parent.name
    name = name.removeprefix("eval_").removesuffix("_v55")
    return name, statistics.mean(values), len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--control", default=None, help="skupina, s ktorou sa porovnáva rozptyl")
    args = parser.parse_args()

    groups: Dict[str, List[tuple[str, float]]] = defaultdict(list)
    scene_counts = set()
    for path in args.paths:
        if path.is_dir():
            path = path / "metrics.json"
        if not path.exists():
            continue
        name, mean_iou, n = run_iou(path)
        groups[SEED_SUFFIX.sub("", name)].append((name, mean_iou))
        scene_counts.add(n)

    if not groups:
        raise SystemExit("Žiadne výsledky sa nenašli.")
    if len(scene_counts) > 1:
        print(f"POZOR: behy merané na rôznom počte scén {sorted(scene_counts)} — "
              f"priemery nie sú porovnateľné.\n")

    print(f"{'skupina':<22} {'sidov':>5} {'priemer':>8} {'odchýlka':>9} {'rozpätie':>9}   jednotlivé")
    print("-" * 96)
    stats_by_group = {}
    for group in sorted(groups, key=lambda g: -statistics.mean(v for _, v in groups[g])):
        values = sorted(v for _, v in groups[group])
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        spread = max(values) - min(values)
        stats_by_group[group] = (values, mean, sd)
        shown = " ".join(f"{v:.4f}" for v in values)
        print(f"{group:<22} {len(values):>5} {mean:>8.4f} {sd:>9.4f} {spread:>9.4f}   {shown}")

    control = args.control
    if control and control in stats_by_group and scipy_stats is not None:
        c_values, _, c_sd = stats_by_group[control]
        print(f"\n=== F-test rozptylu proti kontrole `{control}` (sd {c_sd:.4f}) ===\n")
        print(f"{'skupina':<22} {'sd':>8} {'pomer rozptylov':>17} {'p':>9}")
        print("-" * 60)
        for group, (values, _, sd) in stats_by_group.items():
            if group == control or len(values) < 2 or sd == 0:
                continue
            ratio = (c_sd ** 2) / (sd ** 2)
            df1, df2 = len(c_values) - 1, len(values) - 1
            p_value = 1 - scipy_stats.f.cdf(ratio, df1, df2) if ratio > 1 else scipy_stats.f.cdf(ratio, df1, df2)
            mark = "*" if p_value < 0.05 else " "
            print(f"{group:<22} {sd:>8.4f} {ratio:>17.2f} {p_value:>9.4f}{mark}")
        print("\npomer > 1 znamená, že skupina je STABILNEJŠIA než kontrola.")
        print("* rozdiel rozptylov je preukázaný (α = 0.05). Pri 4 sidoch je F(3,3) tupý nástroj —")
        print("  kritická hodnota ~9.3, takže menšie zlepšenia stability nedokáže odhaliť.")

        # Rozptyl bol pôvodná otázka, ale keď sa priemer skupiny pohne, treba ho otestovať
        # tiež — inak by sa „vyzerá lepšie“ vydávalo za výsledok. Welch nepredpokladá
        # rovnaké rozptyly, čo je tu podstatné: práve rozptylmi sa skupiny líšia.
        print(f"\n=== Welchov t-test PRIEMEROV proti kontrole `{control}` ===\n")
        print(f"{'skupina':<22} {'Δ priemer':>10} {'t':>7} {'p':>9} {'p Holm':>9}")
        print("-" * 62)
        c_mean = statistics.mean(c_values)
        rows, raw_p = [], []
        for group, (values, mean, _) in stats_by_group.items():
            if group == control or len(values) < 2:
                continue
            result = scipy_stats.ttest_ind(values, c_values, equal_var=False)
            rows.append((group, mean - c_mean, float(result.statistic), float(result.pvalue)))
            raw_p.append(float(result.pvalue))

        order = sorted(range(len(raw_p)), key=lambda i: raw_p[i])
        adjusted = [0.0] * len(raw_p)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (len(raw_p) - rank) * raw_p[idx]))
            adjusted[idx] = running

        for (group, delta, t_stat, p_value), p_adj in zip(rows, adjusted):
            mark = "*" if p_adj < 0.05 else " "
            print(f"{group:<22} {delta:>+10.4f} {t_stat:>7.2f} {p_value:>9.4f} {p_adj:>8.4f}{mark}")
        print("\nKorekcia na mnohonásobnosť je nutná: skupiny sa porovnávajú s jednou kontrolou,")
        print("takže bez nej by stačilo skúsiť dosť variantov, aby jeden „vyšiel“.")


if __name__ == "__main__":
    main()
