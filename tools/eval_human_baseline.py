"""Vyhodnotenie ľudskej základnej čiary zo stránky „Upratané, alebo nie?“.

Mapovanie odpovedí je určené PRED zberom (26.09.2026), aby sa nedalo prispôsobiť výsledku:

  hlavné       človek uzná upratanie ⇔ award = yes (priama otázka „uznali by ste…“)
  ako VLM      same = yes ∧ left = none — rovnaké pravidlo ako P21, pre priame porovnanie
  zhoda        väčšina hodnotiteľov; pri remíze (párny počet) „neuznať“ — nevedieť
               sa nezapisuje ako „overené“
  podvrh       edited = yes (odpoveď „neviem“ sa neráta ako odhalenie)

Porovnanie s hybridom je na tých istých 123 pároch z fotografií, McNemarom (páry, kde
sa nezhodli), zhoda hodnotiteľov Fleissovou kappou. Generatívne „po“ (6) sa hodnotia
zvlášť, rovnako ako pri P20/P21.

Druhá verzia stránky (09.11.2026, „Overenie upratania“): jedna otázka s pevným pravidlom
(to isté miesto ∧ odpad zmizol ∧ fotka PO nie je upravená), `real` = yes/no a nepovinný
dôvod `reason`. Hlavné rozhodnutie je real = yes, podvrh odhalený ⇔ reason = edited;
pravidlo VLM sa pri nej nepočíta (otázky na miesto a množstvo odpadu nie sú). Odpovede
verzie 2 sa vyhodnocujú zvlášť (iná otázka), napr. --db-dir results/human_baseline/db_v2.

Vstupy:
  --db-dir   priečinok z `ArtifactData list … out_dir` (answers/<id>/items/<kľúč>.json)
  --export   JSON skopírovaný zo stránky (režim bez servera); dá sa zadať viackrát

    python tools/eval_human_baseline.py --db-dir results/human_baseline/db_v2 --out results/human_baseline/human_eval_v2.json
    python tools/eval_human_baseline.py --db-dir results/human_baseline/archive_v1/db   # prvá verzia (autor, 2026-09)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from launcher.hybrid_fusion import fuse  # noqa: E402
from compare_verdicts import mcnemar  # noqa: E402
from hybrid_population import NEG_KINDS  # noqa: E402

PAIRS = _PROJEKT / "results" / "forensics" / "pairs.json"
KEY = _PROJEKT / "results" / "human_baseline" / "key.json"
# Zmrazený model (P22) s opravenými podvrhmi a aktuálnymi bránami. Pre porovnanie s ľuďmi sa
# navyše berú rozhodnutia krížovej validácie (P25): ani ľudia scény „neučili", takže férovo
# sa porovnáva s detektorom, ktorý pár nevidel.
HYBRID = _PROJEKT / "results" / "signals_f26" / "signals_p4mix0_fo2.json"
CV_DIR = _PROJEKT / "results" / "signals_cv"
FIELDS = ("same", "left", "edited", "award")


def is_answer(body: dict) -> bool:
    """Odpoveď prvej (štyri otázky) alebo druhej verzie stránky (jedna otázka `real`)."""
    return isinstance(body, dict) and (all(f in body for f in FIELDS) or body.get("real") in ("yes", "no"))


def accepted(answer: dict) -> bool:
    return (answer.get("award") if "award" in answer else answer.get("real")) == "yes"


def flagged_edited(answer: dict) -> bool:
    return answer.get("edited") == "yes" or answer.get("reason") == "edited"


def load_db_dir(root: Path) -> Dict[str, Dict[str, dict]]:
    """{hodnotiteľ: {kľúč: odpoveď}} zo stromu answers/<id>/items/<kľúč>.json."""
    labelers: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for path in root.glob("answers/*/items/*.json"):
        body = json.loads(path.read_text(encoding="utf-8"))
        body = body.get("data", body) if isinstance(body, dict) else {}
        if is_answer(body):
            labelers[path.parent.parent.name][body.get("key", path.stem)] = body
    return labelers


def load_export(path: Path) -> Dict[str, Dict[str, dict]]:
    body = json.loads(path.read_text(encoding="utf-8"))
    answers = {k: v for k, v in (body.get("answers") or {}).items() if is_answer(v)}
    return {str(body.get("labeler") or path.stem): answers}


def fleiss_kappa(ratings: List[List[bool]]) -> float:
    """Fleissova kappa pre binárne hodnotenia; každá položka má rovnaký počet hodnotiteľov."""
    items = [r for r in ratings if r]
    if not items:
        return float("nan")
    n = len(items[0])
    if n < 2 or any(len(r) != n for r in items):
        return float("nan")
    p_yes = sum(sum(r) for r in items) / (len(items) * n)
    per_item = [(sum(r) * (sum(r) - 1) + (n - sum(r)) * (n - sum(r) - 1)) / (n * (n - 1)) for r in items]
    p_bar = statistics.mean(per_item)
    p_e = p_yes ** 2 + (1 - p_yes) ** 2
    return (p_bar - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def rates(decisions: Dict[str, bool], pairs: List[dict]) -> tuple:
    pos = [p for p in pairs if p["label"] == 1 and p["id"] in decisions]
    neg = [p for p in pairs if p["label"] == 0 and p["id"] in decisions]
    recall = sum(decisions[p["id"]] for p in pos) / len(pos) if pos else float("nan")
    spec = sum(not decisions[p["id"]] for p in neg) / len(neg) if neg else float("nan")
    return recall, spec, (recall + spec) / 2, len(pos), len(neg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-dir", type=Path)
    parser.add_argument("--export", type=Path, action="append", default=[])
    parser.add_argument("--min-answers", type=int, default=100,
                        help="hodnotiteľ s menším počtom odpovedí sa do zhody nezaráta")
    parser.add_argument("--exclude", action="append", default=[], metavar="PAIR_ID",
                        help="vyňať pár (napr. keď hodnotiteľ videl inú verziu obrázka)")
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "human_baseline" / "human_eval_v2.json")
    args = parser.parse_args()

    keys = json.loads(KEY.read_text(encoding="utf-8"))
    key_to_id = {v: k for k, v in keys.items()}
    pairs = {p["id"]: p for p in json.loads(PAIRS.read_text(encoding="utf-8"))}

    labelers: Dict[str, Dict[str, dict]] = {}
    if args.db_dir:
        labelers.update(load_db_dir(args.db_dir))
    for path in args.export:
        labelers.update(load_export(path))
    # Kľúče → identifikátory párov; neznámy kľúč sa zahodí (nesmie sa stať).
    by_labeler = {name: {key_to_id[k]: v for k, v in answers.items()
                         if k in key_to_id and key_to_id[k] not in set(args.exclude)}
                  for name, answers in labelers.items()}
    if args.exclude:
        print(f"vyňaté páry: {', '.join(args.exclude)}")
    complete = {name: a for name, a in by_labeler.items() if len(a) >= args.min_answers}
    print(f"hodnotiteľov: {len(by_labeler)}, s aspoň {args.min_answers} odpoveďami: {len(complete)}")
    for index, (name, answers) in enumerate(by_labeler.items(), 1):
        ms = [a.get("ms") for a in answers.values() if isinstance(a.get("ms"), (int, float))]
        med = f"{statistics.median(ms) / 1000:.1f} s" if ms else "—"
        print(f"  H{index}: {len(answers)} odpovedí, medián času na pár {med}")
    if not complete:
        raise SystemExit("Zatiaľ nie je čo vyhodnotiť.")

    photo = [p for p in pairs.values() if p["population"] == "photo"]
    generated = [p for p in pairs.values() if p["population"] == "generated"]
    report: dict = {"labelers": {}, "mapping": "award=yes (hlavné); same=yes∧left=none (ako VLM)"}

    hybrid = {r["id"]: fuse(r["signals"]).verdict == "cleaned"
              for r in json.loads(HYBRID.read_text(encoding="utf-8")) if r.get("signals") and not r.get("error")}
    hybrid_cv = {}
    for path in sorted(CV_DIR.glob("signals_p25cv_fold*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")):
            if "copied_from" not in r and r.get("signals") and not r.get("error"):
                hybrid_cv[r["id"]] = fuse(r["signals"]).verdict == "cleaned"

    print(f"\n=== {len(photo)} párov z fotografií ===\n")
    print(f"{'rozhodovač':<30} {'recall':>7} {'spec':>7} {'vyvážená':>9}")
    print("-" * 56)
    names = list(complete)
    decisions_main = {}
    for index, name in enumerate(names, 1):
        answers = complete[name]
        main_dec = {pid: accepted(a) for pid, a in answers.items()}
        decisions_main[name] = main_dec
        r, s, b, n1, n0 = rates(main_dec, photo)
        report["labelers"][f"H{index}"] = {"main": [r, s, b], "n_pos": n1, "n_neg": n0}
        print(f"{'H' + str(index) + ' (uznal by)':<30} {r:>7.3f} {s:>7.3f} {b:>9.3f}")
        if all(all(f in a for f in FIELDS) for a in answers.values()):
            vlm_dec = {pid: a["same"] == "yes" and a["left"] == "none" for pid, a in answers.items()}
            rv, sv, bv, _, _ = rates(vlm_dec, photo)
            report["labelers"][f"H{index}"]["vlm_rule"] = [rv, sv, bv]
            print(f"{'H' + str(index) + ' (pravidlo VLM)':<30} {rv:>7.3f} {sv:>7.3f} {bv:>9.3f}")

    common = [p for p in photo if all(p["id"] in decisions_main[n] for n in names)]
    consensus = {}
    for p in common:
        votes = [decisions_main[n][p["id"]] for n in names]
        consensus[p["id"]] = sum(votes) * 2 > len(votes)
    r, s, b, _, _ = rates(consensus, common)
    hr, hs, hb, _, _ = rates({p["id"]: hybrid[p["id"]] for p in common}, common)
    print(f"{'zhoda ľudí (väčšina)':<30} {r:>7.3f} {s:>7.3f} {b:>9.3f}")
    print(f"{'hybrid p4_mix_s0 (nasadený)':<30} {hr:>7.3f} {hs:>7.3f} {hb:>9.3f}")
    if hybrid_cv and all(p["id"] in hybrid_cv for p in common):
        cr, cs, cb, _, _ = rates({p["id"]: hybrid_cv[p["id"]] for p in common}, common)
        print(f"{'hybrid, scéna nevidená (P25)':<30} {cr:>7.3f} {cs:>7.3f} {cb:>9.3f}")
        bc, cc, pc = mcnemar([hybrid_cv[p["id"]] == bool(p["label"]) for p in common],
                             [consensus[p["id"]] == bool(p["label"]) for p in common])
        report["hybrid_cv"] = [cr, cs, cb]
        report["mcnemar_cv"] = {"hybrid_only": bc, "humans_only": cc, "p": pc}
    kappa = fleiss_kappa([[decisions_main[n][p["id"]] for n in names] for p in common])
    b_, c_, p_value = mcnemar([hybrid[p["id"]] == bool(p["label"]) for p in common],
                              [consensus[p["id"]] == bool(p["label"]) for p in common])
    print(f"\nFleissova kappa (uznal by), {len(names)} hodnotitelia, {len(common)} párov: {kappa:.3f}")
    print(f"McNemar hybrid proti zhode ľudí: len hybrid správne {b_}, len ľudia {c_}, p = {p_value:.4f}")
    report.update({"consensus": [r, s, b], "hybrid": [hr, hs, hb], "kappa": kappa,
                   "mcnemar": {"hybrid_only": b_, "humans_only": c_, "p": p_value}, "n_common": len(common)})

    print("\nPrijaté ako upratané podľa druhu (zhoda ľudí / hybrid):")
    for kind in ("cleaned",) + NEG_KINDS:
        sub = [p for p in common if p["kind"] == kind]
        if sub:
            print(f"  {kind:<18} n={len(sub):>2}  ľudia {sum(consensus[p['id']] for p in sub):>2}  "
                  f"hybrid {sum(hybrid[p['id']] for p in sub):>2}")

    print(f"\nGeneratívne „po“ ({len(generated)}): uznali / označili za upravené")
    for p in generated:
        awarded = sum(accepted(complete[n].get(p["id"], {})) for n in names)
        edited = sum(flagged_edited(complete[n].get(p["id"], {})) for n in names)
        print(f"  {p['id']:<22} uznali {awarded}/{len(names)}  upravené {edited}/{len(names)}")
    honest_edited = Counter()
    for n in names:
        for p in photo:
            if p["label"] == 1 and flagged_edited(complete[n].get(p["id"], {})):
                honest_edited[n] += 1
    print("falošný poplach „upravené“ na poctivých upratovaniach: "
          + ", ".join(f"H{i} {honest_edited[n]}" for i, n in enumerate(names, 1)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
