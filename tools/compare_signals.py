"""Porovnanie cache signálov hybridu: predchádzajúci model detektora oproti novému.

Prečo: hybrid sa neopiera o IoU masky, ale o ÚBYTOK PLOCHY medzi «pred» a «po»
(váha 0.3 vo fúzii). Zlepšenie IoU detektora nezaručuje zlepšenie úbytku plochy:
ak model nájde viac odpadu aj na «pred», aj na «po», rozdiel sa nezmení.
Tento skript ukazuje, čo sa presne zmenilo v signáloch, a nielen vo výslednej metrike.

    python tools/compare_signals.py baseline.json new.json
    python tools/compare_signals.py baseline.json new.json --signal yolo_area_removal
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# Signály, ktoré reálne vstupujú do rozhodnutia (pozri launcher/hybrid_fusion.py).
KEY_SIGNALS = (
    "yolo_area_removal",
    "dirty_delta",
    "clip_litter_delta",
    "before_conf",
    "before_inst",
    "before_area_ratio",
)


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for item in data:
        sig = item.get("signals") or {}
        out[str(item.get("id"))] = {
            "label": item.get("label"),
            "kind": item.get("kind"),
            "signals": sig,
        }
    return out


def num(value) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path, help="cache signálov predchádzajúceho modelu")
    ap.add_argument("new", type=Path, help="cache signálov nového modelu")
    ap.add_argument("--signal", default=None, help="ukázať páry s najväčšou zmenou tohto signálu")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    base, new = load(args.baseline), load(args.new)
    common = sorted(set(base) & set(new))
    print("záznamov: základ %d, nový %d, spoločných %d" % (len(base), len(new), len(common)))
    if not common:
        raise SystemExit("žiadne spoločné záznamy — cache sú z rôznych sád")

    # Rozdeľujeme podľa označenia: upratovanie (1) a neupratovanie (0). Signály majú rásť v prvej
    # a nerásť v druhej — inak zlepšenie detektora verdiktu nepomáha.
    groups = {1: [k for k in common if base[k]["label"] == 1],
              0: [k for k in common if base[k]["label"] == 0]}
    print("  z toho upratovaní: %d, neupratovaní: %d" % (len(groups[1]), len(groups[0])))

    print()
    print("%-22s %-11s %9s %9s %9s   %s" % ("signál", "skupina", "základ", "nový", "rozdiel", "vzrástol/klesol"))
    print("-" * 88)
    for sig in KEY_SIGNALS:
        for label in (1, 0):
            vals = [(num(base[k]["signals"].get(sig)), num(new[k]["signals"].get(sig)))
                    for k in groups[label]]
            vals = [(a, b) for a, b in vals if a is not None and b is not None]
            if not vals:
                continue
            mb = statistics.mean(a for a, _ in vals)
            mn = statistics.mean(b for _, b in vals)
            up = sum(1 for a, b in vals if b > a + 1e-6)
            down = sum(1 for a, b in vals if b < a - 1e-6)
            name = "upratovanie" if label == 1 else "neupratovanie"
            print("%-22s %-11s %9.4f %9.4f %+9.4f   %d / %d" % (sig, name, mb, mn, mn - mb, up, down))
        print()

    print("Ako čítať: pri signáloch skupiny «upratovanie» je rast dobrý, pri «neupratovanie» — zlý")
    print("(rastie riziko, že sa podvod pokladá za upratovanie). Rozhodujúci signál — yolo_area_removal,")
    print("jeho odstránenie stálo 0.103 vyváženej presnosti v ablation z 2026-08-02.")

    if args.signal:
        sig = args.signal
        rows = []
        for k in common:
            a, b = num(base[k]["signals"].get(sig)), num(new[k]["signals"].get(sig))
            if a is None or b is None:
                continue
            rows.append((b - a, k, a, b, base[k]["label"], base[k]["kind"]))
        rows.sort(key=lambda r: -abs(r[0]))
        print()
        print("najväčšie zmeny %s:" % sig)
        print("%-26s %6s %8s %8s %9s  %s" % ("pár", "značka", "základ", "nový", "rozdiel", "typ"))
        for d, k, a, b, lab, kind in rows[: args.top]:
            print("%-26s %6s %8.4f %8.4f %+9.4f  %s" % (k[:25], lab, a, b, d, kind))


if __name__ == "__main__":
    main()
