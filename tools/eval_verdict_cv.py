"""Krížová validácia verdiktu hybridu (P25): každý pár posúdi detektor, ktorý jeho scénu nevidel.

Záznamy z `signals_p25cv_fold<k>.json` bez poľa `copied_from` sú páry foldu k spočítané modelom
foldu k (P24); spolu dajú celú populáciu, ktorú hodnotí aj nasadený model. Tá sa filtruje
rovnako ako všade (`tools/hybrid_population.py`: bez duplikátu, kópií a generovaných „po"),
verdikt sa berie pri nasadených prahoch a porovná McNemarom s nasadeným `p4_mix_s0`
(`signals_p4mix0_fo2.json`) na tých istých pároch. Fúzia je aktuálna produkčná.

    python tools/eval_verdict_cv.py --dir results/signals_cv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from launcher.hybrid_fusion import fuse  # noqa: E402
from compare_verdicts import mcnemar  # noqa: E402
from hybrid_population import NEG_KINDS, photo_population  # noqa: E402


def auc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def summarize(records):
    pos = [r for r in records if r["label"] == 1]
    neg = [r for r in records if r["label"] == 0]
    dec = {r["id"]: fuse(r["signals"]).verdict == "cleaned" for r in records}
    recall = sum(dec[r["id"]] for r in pos) / len(pos)
    spec = sum(not dec[r["id"]] for r in neg) / len(neg)
    scores_p = [fuse(r["signals"]).score for r in pos]
    scores_n = [fuse(r["signals"]).score for r in neg]
    return {"recall": recall, "spec": spec, "balanced": (recall + spec) / 2,
            "auc": auc(scores_p, scores_n), "n_pos": len(pos), "n_neg": len(neg)}, dec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--prefix", default="signals_p25cv_fold", help="meno cache foldu bez čísla a .json")
    parser.add_argument("--reference", default="signals_p4mix0_fo2.json", help="cache hotového modelu na porovnanie")
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "cv" / "verdict_cv.json")
    args = parser.parse_args()

    cv_records, per_fold = [], {}
    for k in range(args.folds):
        fresh = [r for r in json.loads((args.dir / f"{args.prefix}{k}.json").read_text(encoding="utf-8"))
                 if "copied_from" not in r]
        per_fold[k] = len(fresh)
        cv_records.extend(fresh)
    shipped = json.loads((args.dir / args.reference).read_text(encoding="utf-8"))

    def population(records):
        pop, _, note = photo_population(records)
        return [r for r in pop if r.get("signals") and not r.get("error")
                and (r["kind"] == "cleaned" or r["kind"] in NEG_KINDS)], note

    cv_pop, note = population(cv_records)
    sh_pop, _ = population(shipped)
    common = sorted({r["id"] for r in cv_pop} & {r["id"] for r in sh_pop})
    cv_pop = [r for r in cv_pop if r["id"] in common]
    sh_pop = [r for r in sh_pop if r["id"] in common]
    labels = {r["id"]: r["label"] for r in cv_pop}
    print(f"záznamov z foldov: {per_fold}; populácia: {len(common)} párov ({note})\n")

    cv_sum, cv_dec = summarize(cv_pop)
    sh_sum, sh_dec = summarize(sh_pop)
    print(f"{'detektor':<34} {'recall':>7} {'spec':>7} {'vyvážená':>9} {'AUC':>6}")
    print("-" * 68)
    for name, s in (("krížová validácia (scéna nevidená)", cv_sum), (f"hotový ({args.reference})", sh_sum)):
        print(f"{name:<34} {s['recall']:>7.3f} {s['spec']:>7.3f} {s['balanced']:>9.3f} {s['auc']:>6.3f}")
    b, c, p = mcnemar([sh_dec[i] == bool(labels[i]) for i in common], [cv_dec[i] == bool(labels[i]) for i in common])
    print(f"\nMcNemar: len nasadený správne {b}, len CV správne {c}, p = {p:.4f}")

    print("\nPrijaté ako upratané podľa druhu (CV / nasadený):")
    for kind in ("cleaned",) + NEG_KINDS:
        ids = [r["id"] for r in cv_pop if r["kind"] == kind]
        if ids:
            print(f"  {kind:<18} n={len(ids):>2}  CV {sum(cv_dec[i] for i in ids):>2}  nasadený {sum(sh_dec[i] for i in ids):>2}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"cv": cv_sum, "shipped": sh_sum, "mcnemar": {"shipped_only": b, "cv_only": c, "p": p},
                                    "n": len(common), "per_fold_records": per_fold}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
