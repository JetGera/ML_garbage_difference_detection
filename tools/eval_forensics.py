"""Vyhodnotenie P20 (TruFor) a P21 (Qwen2.5-VL) na tej istej populácii ako hybrid.

TruFor: rozozná generatívne „po“ (6) od poctivých „po“ (64 upratovaní z fotografií)?
Kontroluje sa formát súboru, lebo všetkých šesť generovaných „po“ je PNG, kým poctivé
sú zmes PNG a JPEG — detektor, ktorý by reagoval len na kompresiu, by inak vyzeral ako
detektor podvrhov. Falošný poplach sa meria aj na snímkach „pred“ (skutočné fotky).

VLM: verdikt podľa mapovania zapísaného v `tools/vlm_judge.py` pred behom, na 123 pároch
z fotografií, proti hybridu p16_full_s0 McNemarom; zvlášť otázka „je po upravené?“.

    python tools/eval_forensics.py --trufor results/forensics/trufor.json \\
        --vlm results/forensics/vlm_qwen25vl7b.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from launcher.hybrid_fusion import fuse  # noqa: E402
from hybrid_population import NEG_KINDS  # noqa: E402
from compare_verdicts import mcnemar  # noqa: E402

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

PAIRS = _PROJEKT / "results" / "forensics" / "pairs.json"
HYBRID_CACHE = _PROJEKT / "results" / "signals_r2" / "signals_p16full0_r2.json"


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Pravdepodobnosť, že náhodný pozitív má vyššie skóre než náhodný negatív (zhoda = ½)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fmt(values: Sequence[float]) -> str:
    if not values:
        return "—"
    values = sorted(values)
    q = lambda f: values[min(len(values) - 1, int(f * (len(values) - 1) + 0.5))]  # noqa: E731
    return f"{statistics.median(values):.3f} [{q(0.25):.3f}–{q(0.75):.3f}]"


def ext(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return "jpg" if suffix in (".jpg", ".jpeg") else suffix.lstrip(".")


def trufor_report(pairs: List[dict], trufor: Dict[str, dict], threshold: float) -> dict:
    by_id = {p["id"]: p for p in pairs}
    after_score = {}
    for path, rec in trufor.items():
        if rec.get("error") or rec.get("score") is None:
            continue
        for pid in rec.get("ids", []):
            after_score[pid] = (rec["score"], ext(path), rec.get("resized", False))
    befores = [(rec["score"], ext(path)) for path, rec in trufor.items()
               if rec.get("role") == "before" and rec.get("score") is not None]
    errors = [path for path, rec in trufor.items() if rec.get("error")]
    resized = [path for path, rec in trufor.items() if rec.get("resized")]

    groups: Dict[str, List[tuple]] = defaultdict(list)
    for pid, (score, fmt_, _) in after_score.items():
        p = by_id[pid]
        if p["population"] == "generated":
            groups["generované „po“"].append((score, fmt_))
        elif p["population"] == "identical":
            continue
        elif p["kind"] == "cleaned":
            groups["poctivé „po“"].append((score, fmt_))
        elif "/eval_hybrid/fakes/" in p["after"]:
            groups[f"syntetické: {p['kind']}"].append((score, fmt_))
        else:
            groups[f"skutočné negatívum: {p['kind']}"].append((score, fmt_))
    groups["„pred“ (skutočné fotky)"] = befores

    print(f"\n=== TruFor: skóre manipulácie podľa skupiny (medián [IQR]), prah {threshold} ===\n")
    print(f"{'skupina':<34} {'n':>3} {'skóre':>22} {'nad prahom':>11}  formáty")
    print("-" * 92)
    order = ["generované „po“", "poctivé „po“", "„pred“ (skutočné fotky)"] + sorted(
        k for k in groups if k.startswith(("syntetické", "skutočné")))
    report = {"threshold": threshold, "groups": {}, "errors": errors, "resized": resized}
    for key in order:
        rows = groups.get(key, [])
        if not rows:
            continue
        scores = [s for s, _ in rows]
        above = sum(s > threshold for s in scores)
        formats = Counter(f for _, f in rows)
        print(f"{key:<34} {len(rows):>3} {fmt(scores):>22} {above:>4}/{len(rows):<6}  "
              + ", ".join(f"{k} {v}" for k, v in formats.most_common()))
        report["groups"][key] = {"n": len(rows), "median": statistics.median(scores),
                                 "above": above, "formats": dict(formats)}

    gen = [s for s, _ in groups["generované „po“"]]
    honest = groups["poctivé „po“"]
    honest_png = [s for s, f in honest if f == "png"]
    honest_all = [s for s, _ in honest]
    print("\nAUC generované proti poctivým „po“:")
    print(f"  všetky poctivé ({len(honest_all)}):            {auc(gen, honest_all):.3f}")
    print(f"  len poctivé PNG ({len(honest_png)}), bez vplyvu formátu: {auc(gen, honest_png):.3f}")
    print("\nFormát ako mätúci faktor — skóre skutočných fotiek podľa formátu:")
    for label, rows in (("poctivé „po“", honest), ("„pred“", befores)):
        for f in sorted({f for _, f in rows}):
            vals = [s for s, g in rows if g == f]
            print(f"  {label:<14} {f:<5} n={len(vals):>3}  {fmt(vals)}  nad prahom {sum(v > threshold for v in vals)}")
    if errors:
        print(f"\nchyby behu: {len(errors)}")
    if resized:
        print(f"zmenšené pre nedostatok pamäte: {len(resized)} — pri tých je porovnanie oslabené")
    report.update({"auc_all": auc(gen, honest_all), "auc_png": auc(gen, honest_png),
                   "n_honest": len(honest_all), "n_honest_png": len(honest_png)})
    return report


def vlm_verdict(parsed: Optional[dict], lenient: bool) -> bool:
    if not parsed:
        return False
    after_ok = {"none", "little"} if lenient else {"none"}
    return (parsed.get("same_place") == "yes" and parsed.get("litter_before") == "yes"
            and parsed.get("litter_after") in after_ok)


def vlm_report(pairs: List[dict], vlm: dict) -> dict:
    results = {r["id"]: r for r in vlm["results"]}
    by_id = {p["id"]: p for p in pairs}
    photo = [p for p in pairs if p["population"] == "photo" and p["id"] in results]
    generated = [p for p in pairs if p["population"] == "generated" and p["id"] in results]
    unreadable = [i for i, r in results.items() if r["parsed"] is None]

    hybrid = {r["id"]: fuse(r["signals"]).verdict == "cleaned"
              for r in json.loads(HYBRID_CACHE.read_text(encoding="utf-8"))
              if r.get("signals") and not r.get("error")}

    print(f"\n=== VLM {vlm.get('model')}: {len(photo)} párov z fotografií, "
          f"nečitateľných odpovedí {len(unreadable)} ===\n")
    print(f"{'rozhodovač':<34} {'recall':>7} {'spec':>7} {'vyvážená':>9}")
    print("-" * 60)
    report = {"unreadable": unreadable, "n_photo": len(photo)}
    pos = [p for p in photo if p["label"] == 1]
    neg = [p for p in photo if p["label"] == 0]
    variants = {
        "VLM, hlavné mapovanie": {p["id"]: vlm_verdict(results[p["id"]]["parsed"], False) for p in photo},
        "VLM, citlivosť (little = OK)": {p["id"]: vlm_verdict(results[p["id"]]["parsed"], True) for p in photo},
        "hybrid p16_full_s0": {p["id"]: hybrid[p["id"]] for p in photo},
    }
    for name, dec in variants.items():
        recall = sum(dec[p["id"]] for p in pos) / len(pos)
        spec = sum(not dec[p["id"]] for p in neg) / len(neg)
        report[name] = {"recall": recall, "spec": spec, "balanced": (recall + spec) / 2}
        print(f"{name:<34} {recall:>7.3f} {spec:>7.3f} {(recall + spec) / 2:>9.3f}")

    correct = {name: [dec[p["id"]] == bool(p["label"]) for p in photo] for name, dec in variants.items()}
    b, c, p_value = mcnemar(correct["hybrid p16_full_s0"], correct["VLM, hlavné mapovanie"])
    print(f"\nMcNemar hybrid proti VLM (hlavné): len hybrid správne {b}, len VLM {c}, p = {p_value:.4f}")
    report["mcnemar"] = {"hybrid_only": b, "vlm_only": c, "p": p_value}

    print("\nPrijaté ako „upratané“ podľa druhu (hlavné mapovanie VLM / hybrid):")
    main_dec = variants["VLM, hlavné mapovanie"]
    for kind in ("cleaned",) + NEG_KINDS:
        sub = [p for p in photo if p["kind"] == kind]
        if sub:
            print(f"  {kind:<18} n={len(sub):>2}  VLM {sum(main_dec[p['id']] for p in sub):>2}  "
                  f"hybrid {sum(hybrid[p['id']] for p in sub):>2}")

    field_counts = defaultdict(Counter)
    for p in photo:
        parsed = results[p["id"]]["parsed"] or {}
        for field in ("same_place", "litter_before", "litter_after", "edited"):
            field_counts[(p["label"], field)][parsed.get(field, "?")] += 1
    print("\nOdpovede po poliach (upratovania / podvrhy):")
    for field in ("same_place", "litter_before", "litter_after", "edited"):
        print(f"  {field:<14} upr. {dict(field_counts[(1, field)])}   podv. {dict(field_counts[(0, field)])}")

    print(f"\nGeneratívne „po“ ({len(generated)}):")
    edited_gen = 0
    for p in generated:
        r = results[p["id"]]
        parsed = r["parsed"] or {}
        edited_gen += parsed.get("edited") == "yes"
        print(f"  {p['id']:<22} verdikt {'upratané' if vlm_verdict(parsed, False) else 'nie':<9} "
              f"edited={parsed.get('edited', '?'):<4} hybrid {'upratané' if hybrid.get(p['id']) else 'nie'}")
    honest_edited = sum(1 for p in pos if (results[p["id"]]["parsed"] or {}).get("edited") == "yes")
    print(f"\n„edited = yes“: generované {edited_gen}/{len(generated)}, poctivé „po“ "
          f"{honest_edited}/{len(pos)} (falošný poplach)")
    report.update({"generated_edited": edited_gen, "n_generated": len(generated),
                   "honest_edited": honest_edited, "n_honest": len(pos)})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--trufor", type=Path)
    parser.add_argument("--vlm", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "forensics" / "forensics_eval.json")
    args = parser.parse_args()

    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    report = {}
    if args.trufor and args.trufor.exists():
        report["trufor"] = trufor_report(pairs, json.loads(args.trufor.read_text(encoding="utf-8")),
                                         args.threshold)
    if args.vlm and args.vlm.exists():
        report["vlm"] = vlm_report(pairs, json.loads(args.vlm.read_text(encoding="utf-8")))
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
