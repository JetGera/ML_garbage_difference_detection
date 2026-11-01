"""Porovnanie VERDIKTU dvoch receptov na nevidených scénach (P25/P28/P29): McNemar pár po páre.

Každý recept má päť cache foldov (`<prefix><k>.json`), v ktorých záznamy bez `copied_from`
spočítal model foldu, ktorý scénu páru nevidel. Populácia a fúzia ako v `eval_verdict_cv.py`;
porovnajú sa len páry, ktoré majú oba recepty.

    python tools/compare_verdict_cv.py --dir results/signals_cv \\
        --prefixes signals_p25cv_fold signals_p28cv16_fold --names p4_mix p16_full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
from compare_verdicts import mcnemar  # noqa: E402
from eval_verdict_cv import summarize  # noqa: E402
from hybrid_population import NEG_KINDS, photo_population  # noqa: E402


def load(directory: Path, prefix: str, folds: int) -> dict[str, dict]:
    records = []
    for k in range(folds):
        records += [r for r in json.loads((directory / f"{prefix}{k}.json").read_text(encoding="utf-8"))
                    if "copied_from" not in r]
    pop, _, _ = photo_population(records)
    return {r["id"]: r for r in pop if r.get("signals") and not r.get("error")
            and (r["kind"] == "cleaned" or r["kind"] in NEG_KINDS)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--prefixes", nargs=2, required=True)
    parser.add_argument("--names", nargs=2, default=["A", "B"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    a, b = (load(args.dir, p, args.folds) for p in args.prefixes)
    common = sorted(set(a) & set(b))
    sum_a, dec_a = summarize([a[i] for i in common])
    sum_b, dec_b = summarize([b[i] for i in common])
    labels = {i: bool(a[i]["label"]) for i in common}
    print(f"párov: {len(common)} (oba recepty na nevidených scénach)")
    for name, s in zip(args.names, (sum_a, sum_b)):
        print(f"  {name:<10} úplnosť {s['recall']:.3f}  špecificita {s['spec']:.3f}"
              f"  vyvážená {s['balanced']:.3f}  AUC {s['auc']:.3f}")
    only_a, only_b, p = mcnemar([dec_a[i] == labels[i] for i in common], [dec_b[i] == labels[i] for i in common])
    print(f"McNemar: len {args.names[0]} správne {only_a}, len {args.names[1]} správne {only_b}, p = {p:.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"n": len(common), args.names[0]: sum_a, args.names[1]: sum_b,
                                        "mcnemar": {f"only_{args.names[0]}": only_a, f"only_{args.names[1]}": only_b,
                                                    "p": p}}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
