"""Audit havárií tréningu: NaN v strate proti pravidlu „najlepšia epocha <= 15" (21.09.2026).

Prejde `results/runs/*/results.csv` a pre každý beh zapíše počet epôch, najlepšiu epochu
podľa mAP50(M) (pri detekcii mAP50(B)), prvú epochu s NaN v tréningovej strate a epochu,
od ktorej je validačná strata boxov NaN až do konca („trvalé NaN" = zničená EMA/BatchNorm;
prechodné NaN len v val/seg a val/cls v prvých epochách sú neškodné), a či by beh vylúčilo
pravidlo najlepšej epochy (len behy dlhšie ako 20 epôch).

    python tools/audit_training_nan.py --runs /mnt/project/perun26011508/results/runs \
        --out results/training_nan_audit.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _value(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan


def audit_run(path: Path) -> dict | None:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = [{k.strip(): v.strip() for k, v in row.items() if k} for row in csv.DictReader(fh)]
    if not rows:
        return None
    metric = "metrics/mAP50(M)" if "metrics/mAP50(M)" in rows[0] else "metrics/mAP50(B)"
    if metric not in rows[0]:
        return None
    train_losses = [k for k in rows[0] if k.startswith("train/") and k.endswith("_loss")]
    best_epoch, best, first_train_nan, terminal = None, -1.0, None, None
    for row in rows:
        epoch = int(float(row["epoch"]))
        score = _value(row, metric)
        if not math.isnan(score) and score > best:
            best, best_epoch = score, epoch
        if first_train_nan is None and any(math.isnan(_value(row, k)) for k in train_losses):
            first_train_nan = epoch
        if math.isnan(_value(row, "val/box_loss")):
            terminal = epoch if terminal is None else terminal
        else:
            terminal = None
    epochs = len(rows)
    return {"run": path.parent.name, "epochs": epochs, "best_epoch": best_epoch, "best_map50": round(best, 4),
            "first_train_nan_epoch": first_train_nan, "terminal_nan_epoch": terminal,
            "rule_crash": bool(epochs > 20 and best_epoch is not None and best_epoch <= 15)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = [r for r in (audit_run(p) for p in sorted(args.runs.glob("*/results.csv"))) if r]
    nan = [r for r in runs if r["terminal_nan_epoch"] is not None]
    rule = [r for r in runs if r["rule_crash"]]
    both = [r for r in nan if r["rule_crash"]]
    print(f"behov: {len(runs)}; trvalé NaN: {len(nan)}; pravidlo <= 15: {len(rule)}; oboje: {len(both)}")
    dash = lambda v: "-" if v is None else v  # noqa: E731
    for r in runs:
        if r["terminal_nan_epoch"] is not None or r["rule_crash"] or r["first_train_nan_epoch"] is not None:
            print(f"  {r['run']:<32} epoch {r['epochs']:>3}  najlepšia {r['best_epoch']:>3} ({r['best_map50']:.3f})"
                  f"  NaN v tréningu {dash(r['first_train_nan_epoch']):>3}  trvalé od {dash(r['terminal_nan_epoch']):>3}"
                  f"  pravidlo {'áno' if r['rule_crash'] else 'nie'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": runs, "n_runs": len(runs), "n_terminal_nan": len(nan),
                                    "n_rule_crash": len(rule), "n_both": len(both)}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
