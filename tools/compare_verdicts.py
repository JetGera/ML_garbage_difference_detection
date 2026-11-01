"""McNemarov test nad verdiktmi hybridu: je rozdiel medzi kandidátmi skutočný?

Prečo to existuje
-----------------
`hybrid_check` vypíše jedno číslo — vyváženú presnosť. Rozdiel 0.853 proti 0.822 vyzerá
presvedčivo, lenže pri ~137 položkách sú to približne štyri zmenené rozhodnutia. Bez testu
sa nedá povedať, či ide o lepší model alebo o šum, a výber víťaza podľa takého rozdielu je
presne tá chyba, ktorú sme už raz spravili pri výbere podľa jedného behu.

McNemar je tu správny test: kandidáti rozhodujú o **tých istých** pároch, takže sa počítajú
len položky, kde sa nezhodli (b, c). Zhodné rozhodnutia nenesú informáciu o rozdiele.

Používa rovnakú `fuse()` ako produkcia aj ladenie, takže sa nedá rozísť s tým, čo beží.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launcher.hybrid_fusion import fuse  # noqa: E402
# Tie isté triedy negatív, aké používa `tools/ablation.py` — a teda aj číslo, ktoré
# hlási `hybrid_check`. Bez self-párov: pri ich zahrnutí vyšla špecificita 0.966
# namiesto 0.935 — ten istý model, len ľahšia sada.
from hybrid_population import NEG_KINDS, drop_mirrored_extras, photo_population  # noqa: E402

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None


def decisions(path: Path, include_self: bool = False,
              raw: bool = False) -> Tuple[Dict[str, bool], Dict[str, int], str]:
    """{id: rozhodol „upratané"}, {id: pravdivá značka}, popis vyradených párov."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if raw:
        records, note = drop_mirrored_extras(records), "surová sada (--raw), bez duplikátu scény 67"
    else:
        records, _, note = photo_population(records)
    predicted: Dict[str, bool] = {}
    labels: Dict[str, int] = {}
    for record in records:
        signals = record.get("signals")
        if not signals or record.get("error"):
            continue
        kind = record.get("kind")
        if record["label"] == 0 and not include_self and kind not in NEG_KINDS:
            continue
        result = fuse(signals)
        predicted[record["id"]] = result.verdict == "cleaned"
        labels[record["id"]] = int(record["label"])
    return predicted, labels, note


def balanced_accuracy(predicted: Dict[str, bool], labels: Dict[str, int], ids: List[str]) -> Tuple[float, float, float]:
    pos = [i for i in ids if labels[i] == 1]
    neg = [i for i in ids if labels[i] == 0]
    recall = sum(predicted[i] for i in pos) / len(pos) if pos else 0.0
    spec = sum(not predicted[i] for i in neg) / len(neg) if neg else 0.0
    return recall, spec, (recall + spec) / 2


def mcnemar(a_correct: List[bool], b_correct: List[bool]) -> Tuple[int, int, float]:
    """Vráti (b, c, p). b = A správne & B zle, c = naopak. Exaktný binomický test."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    if b + c == 0:
        return b, c, 1.0
    if scipy_stats is None:
        return b, c, float("nan")
    return b, c, float(scipy_stats.binomtest(b, b + c, 0.5).pvalue)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="signals_*.json")
    parser.add_argument("--baseline", default=None, help="s čím porovnávať (predvolene najlepší)")
    parser.add_argument("--include-self", action="store_true",
                        help="Zarátať aj self-páry. Nafúkne špecificitu — `ablation.py` ich nepočíta.")
    parser.add_argument("--raw", action="store_true",
                        help="Nevyraďovať generované a zhodné „po“ (viď hybrid_population).")
    args = parser.parse_args()

    runs = []
    for path in args.paths:
        name = path.stem.removeprefix("signals_").removesuffix("_v55")
        predicted, labels, note = decisions(path, include_self=args.include_self, raw=args.raw)
        runs.append((name, predicted, labels))

    common = set(runs[0][1])
    for _, predicted, _ in runs[1:]:
        common &= set(predicted)
    ids = sorted(common)
    labels = runs[0][2]
    n_pos = sum(labels[i] == 1 for i in ids)
    print(f"spoločných položiek: {len(ids)}  (kladných {n_pos}, záporných {len(ids) - n_pos})")
    print(f"{note}\n")

    scored = []
    for name, predicted, _ in runs:
        recall, spec, balanced = balanced_accuracy(predicted, labels, ids)
        scored.append((name, predicted, recall, spec, balanced))
    scored.sort(key=lambda row: row[4], reverse=True)

    print(f"{'kandidát':<22} {'recall':>7} {'spec':>7} {'vyvážená':>9}")
    print("-" * 48)
    for name, _, recall, spec, balanced in scored:
        print(f"{name:<22} {recall:>7.3f} {spec:>7.3f} {balanced:>9.3f}")

    base = next((row for row in scored if row[0] == args.baseline), scored[0])
    base_correct = [base[1][i] == bool(labels[i]) for i in ids]

    print(f"\n=== McNemar: {base[0]} proti ostatným ===\n")
    print(f"{'súper':<22} {'Δvyváž.':>9} {'len A':>6} {'len B':>6} {'p':>9}")
    print("-" * 56)
    for name, predicted, _, _, balanced in scored:
        if name == base[0]:
            continue
        other_correct = [predicted[i] == bool(labels[i]) for i in ids]
        b, c, p_value = mcnemar(base_correct, other_correct)
        mark = "*" if p_value < 0.05 else " "
        print(f"{name:<22} {base[4] - balanced:>+9.3f} {b:>6} {c:>6} {p_value:>9.4f}{mark}")

    print("\n'len A' = páry, kde má pravdu iba vedúci; 'len B' = kde iba súper.")
    print("Zhodné rozhodnutia sa nepočítajú — o rozdiele nehovoria nič.")
    print("* rozdiel je štatisticky preukázaný (α = 0.05, bez korekcie na mnohonásobnosť).")


if __name__ == "__main__":
    main()
