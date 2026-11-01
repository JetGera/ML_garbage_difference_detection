"""Rozbor najhorších scén: kde a prečo model zlyháva.

Prečo to patrí do práce
-----------------------
Priemer cez 55 scén povie, aký model je, ale nie **čo s ním je**. Obhajoba sa pýta na
konkrétne zlyhania a na to, či im autor rozumie. Doteraz sa chyby rátali len ako „slepé
scény“ (IoU = 0), čo zlučuje dve celkom odlišné poruchy: model nenašiel nič, a model našiel
niečo úplne inde.

Skript rozdeľuje zlyhania podľa toho, čo sa naozaj stalo:

  slepota        — nenašiel nič (predikcia prázdna). Toto je porucha, ktorá vyrába
                   falošné „upratané“: ak je prázdna snímka „pred“, úbytok vyjde 1.0.
  halucinácia    — našiel plochu tam, kde v anotácii nič nie je (recall aj precision nízke)
  poddetekcia    — trafil správne miesto, ale zachytil málo z neho (vysoká precision, nízky recall)
  preexponovanie — pokryl viac, než mal (vysoký recall, nízka precision)
  hranica        — trafil, ale nepresne po obryse (obe stredné)

Rozdelenie je zámerne hrubé: cieľom je vedieť, KTORÝ mechanizmus prevláda, nie zaviesť
ďalšiu metriku.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def classify(iou: float, recall: float, precision: float, pred_px: float, gt_px: float) -> str:
    """Poradie testov je podstatné.

    Prvá verzia mala pravidlo `iou < 0.05 → halucinácia` pred kontrolou presnosti, a tým
    označila za halucináciu scénu 67: IoU 0.015, ale **presnosť 0.876** — teda všetko, čo
    model našiel, je naozaj odpad, len našiel zlomok z obrovskej anotácie. To nie je falošná
    detekcia, to je ťažká poddetekcia, a je to iný problém s iným riešením. Presnosť sa preto
    testuje skôr než IoU.
    """
    if pred_px == 0:
        return "slepota"
    if precision >= 0.6 and recall < 0.4:
        # Nájde málo, ale správne. Pri veľmi nízkom recalle je to porucha sama osebe.
        return "ťažká poddetekcia" if recall < 0.1 else "poddetekcia"
    if precision < 0.4 and recall >= 0.6:
        return "preexponovanie"
    if iou < 0.05:
        return "halucinácia"
    return "hranica"


def load(path: Path) -> Tuple[str, List[Dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    method = data["methods"][0]
    name = path.parent.name
    if name in {"latest", "metrics.json"}:
        name = path.parent.parent.name
    name = name.removeprefix("eval_").removesuffix("_v55")

    rows = []
    for entry in method.get("entries", []):
        if entry.get("status") == "error":
            rows.append({"pair_id": entry["pair_id"], "kind": "chyba behu", "iou": None})
            continue
        metrics = entry.get("pixel_metrics") or {}
        if metrics.get("iou") is None:
            continue
        rows.append({
            "pair_id": entry["pair_id"],
            "iou": float(metrics["iou"]),
            "recall": float(metrics.get("recall", 0.0)),
            "precision": float(metrics.get("precision", 0.0)),
            "gt_px": float(metrics.get("gt_pixels", 0.0)),
            "pred_px": float(metrics.get("pred_pixels", 0.0)),
            "verdict": entry.get("verdict", "?"),
            "latency": entry.get("latency_ms", 0.0),
            "kind": classify(float(metrics["iou"]), float(metrics.get("recall", 0.0)),
                             float(metrics.get("precision", 0.0)),
                             float(metrics.get("pred_pixels", 0.0)),
                             float(metrics.get("gt_pixels", 0.0))),
        })
    return name, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--worst", type=int, default=10)
    args = parser.parse_args()

    runs = []
    for path in args.paths:
        if path.is_dir():
            path = path / "metrics.json"
        if path.exists():
            runs.append(load(path))

    if not runs:
        raise SystemExit("Nič sa nenačítalo.")

    for name, rows in runs:
        scored = [r for r in rows if r.get("iou") is not None]
        print(f"\n{'=' * 78}\n{name}  —  {len(scored)} scén\n{'=' * 78}")

        counts: Dict[str, int] = {}
        for row in scored:
            counts[row["kind"]] = counts.get(row["kind"], 0) + 1
        total = len(scored)
        print("\nrozdelenie porúch:")
        for kind, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {kind:<16} {count:>3} ({count / total:>4.0%})")

        worst = sorted(scored, key=lambda r: r["iou"])[: args.worst]
        print(f"\n{args.worst} najhorších scén:")
        print(f"{'scéna':<12} {'IoU':>6} {'recall':>7} {'presn.':>7} {'GT px':>9} {'pred px':>9} "
              f"{'porucha':<16} {'verdikt'}")
        print("-" * 96)
        for row in worst:
            print(f"{row['pair_id']:<12} {row['iou']:>6.3f} {row['recall']:>7.3f} "
                  f"{row['precision']:>7.3f} {row['gt_px']:>9.0f} {row['pred_px']:>9.0f} "
                  f"{row['kind']:<16} {row['verdict']}")

    if len(runs) > 1:
        # Scéna, ktorú nezvládne ani jeden kandidát, je vlastnosť dát, nie modelu —
        # a patrí do obmedzení práce, nie do zoznamu chýb na odstránenie.
        common = None
        for _, rows in runs:
            failing = {r["pair_id"] for r in rows if r.get("iou") is not None and r["iou"] < 0.2}
            common = failing if common is None else (common & failing)
        print(f"\n{'=' * 78}")
        print(f"scény pod IoU 0.2 u VŠETKÝCH {len(runs)} kandidátov: "
              f"{', '.join(sorted(common)) if common else 'žiadne'}")
        print("Spoločné zlyhanie je skôr vlastnosť scény (alebo anotácie) než modelu.")


if __name__ == "__main__":
    main()
