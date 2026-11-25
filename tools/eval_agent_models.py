"""P40e–h: porovnanie modelov agentného sudcu (doplnkové, test sa už raz videl).

Rodiny porovnaní podľa plánu v experiments.md (zapísaný pred behom 10.11.2026), Holm v rámci rodiny:
  A  S2 nového modelu (aj s myslením) proti S2 Qwen3-VL-32B (hlavný beh)
  B  tie isté behy proti hybridu CV
  C  myslenie proti greedy toho istého modelu (S2, S0b); 32B-Thinking proti 32B Instruct
Navyše bez korekcie (prieskumné, mimo plánu): M2/C2 proti S2 toho istého modelu, S0b proti 32B,
prekrytie chýb a dodatočný súbor (väčšina) z rôznych modelov — označené ako post hoc.

Chýbajúce behy (napr. DeepSeek ešte beží) sa preskočia.

    python tools/eval_agent_models.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT / "tools"))
sys.path.insert(0, str(PROJEKT))
from compare_verdicts import balanced_accuracy, decisions  # noqa: E402
from agent_judge.split import CV_SIGNALS, load_pairs  # noqa: E402
from eval_agent import holm  # noqa: E402
from eval_agent_robust import ba, compare, load  # noqa: E402

RUNS = PROJEKT / "results" / "agent" / "runs"
OUT = PROJEKT / "results" / "agent" / "agent_models.json"
REF = ("openai_qwen3vl32b", "S2")
MODELS = {  # kľúč → (adresár, popis)
    "q32": ("openai_qwen3vl32b", "Qwen3-VL-32B-Instruct"),
    "q32think": ("openai_qwen3vl32bthink", "Qwen3-VL-32B-Thinking"),
    "q235": ("openai_qwen3vl235b", "Qwen3-VL-235B-A22B-Instruct"),
    "q38": ("openai_qwen38_27b", "Qwen3.8-27B"),
    "ds41": ("openai_dsv41flash", "DeepSeek-V4.1-Flash-1017"),
}


def run(key: str, cond: str) -> dict | None:
    path = RUNS / MODELS[key][0] / f"{cond}.jsonl"
    if not path.exists():
        return None
    recs = load(path)
    return {i: r["cleaned"] for i, r in recs.items()}


def family(title: str, rows: list[tuple[str, dict | None, dict | None]], labels, ids) -> list[dict]:
    print(f"\n== {title}")
    out = [compare(name, a, b, labels, ids) for name, a, b in rows
           if a is not None and b is not None and all(i in a for i in ids) and all(i in b for i in ids)]
    for row, p in zip(out, holm([r["p"] for r in out])):
        row["p_holm"] = round(p, 4)
    print("  p_holm:", {r["pair"]: r["p_holm"] for r in out})
    return out


def main() -> None:
    pairs = {p["id"]: p for p in load_pairs(("photo",)) if p["split"] == "test"}
    cv_pred, labels, _ = decisions(CV_SIGNALS)
    ids = sorted(i for i in pairs if i in cv_pred)
    hyb = {i: cv_pred[i] for i in ids}
    ref = run("q32", "S2")
    print(f"populácia {len(ids)} párov (test, kladných {sum(labels[i] for i in ids)})")
    report: dict = {"population": len(ids), "note": "doplnkové porovnanie; test sa už videl pri 32B"}

    # BA všetkých behov
    table = {}
    for key, (folder, _) in MODELS.items():
        for path in sorted((RUNS / folder).glob("*.jsonl")) if (RUNS / folder).exists() else []:
            pred = {i: r["cleaned"] for i, r in load(path).items()}
            if all(i in pred for i in ids) and not any(s in path.stem for s in ("rep", "ser", "attack", "precrash",
                                                                                 "partial", "card", "subtle", "clean")):
                table[f"{key}/{path.stem}"] = round(ba(pred, labels, ids), 3)
    report["ba"] = table

    new_s2 = [(f"{k}/{c}", run(k, c)) for k, c in
              (("q235", "S2"), ("q38", "S2"), ("q38", "S2_think"), ("q32think", "S2"), ("ds41", "S2"),
               ("ds41", "S2_think"))]
    report["A_vs_q32_S2"] = family("A: S2 proti Qwen3-VL-32B S2", [(f"{n} − q32/S2", a, ref) for n, a in new_s2],
                                   labels, ids)
    report["B_vs_hybrid_cv"] = family("B: proti hybridu CV", [(f"{n} − hybrid_cv", a, hyb) for n, a in new_s2],
                                      labels, ids)
    report["C_thinking"] = family("C: myslenie proti greedy", [
        ("q38 S2_think − S2", run("q38", "S2_think"), run("q38", "S2")),
        ("q38 S0b_think − S0b", run("q38", "S0b_think"), run("q38", "S0b")),
        ("q32think S2 − q32 S2", run("q32think", "S2"), ref),
        ("q32think S0b − q32 S0b", run("q32think", "S0b"), run("q32", "S0b")),
        ("ds41 S2_think − S2", run("ds41", "S2_think"), run("ds41", "S2")),
        ("ds41 S0b_think − S0b", run("ds41", "S0b_think"), run("ds41", "S0b")),
    ], labels, ids)

    print("\n== prieskumné (bez korekcie, mimo plánu)")
    explo = []
    for key in MODELS:
        for cond in ("M2", "C2", "S0b"):
            a, b = run(key, cond), run(key, "S2")
            if a and b:
                explo.append(compare(f"{key} {cond} − S2", a, b, labels, ids))
    for key in ("q235", "q38", "ds41"):
        a = run(key, "S0b")
        if a:
            explo.append(compare(f"{key}/S0b − q32/S0b", a, run("q32", "S0b"), labels, ids))
    a = run("q38", "M2")
    if a:
        explo.append(compare("q38/M2 − q32/S2", a, ref, labels, ids))
        explo.append(compare("q38/M2 − hybrid_cv", a, hyb, labels, ids))
    report["exploratory"] = explo

    # prekrytie chýb S2 a dodatočný súbor (post hoc)
    print("\n== prekrytie chýb S2 (post hoc)")
    s2 = {k: run(k, "S2") for k in MODELS if run(k, "S2")}
    wrong = {k: {i for i in ids if p[i] != bool(labels[i])} for k, p in s2.items()}
    for k, w in wrong.items():
        print(f"  {k:<9} chýb {len(w):>2}: FN {sum(labels[i] for i in w)}, FP {sum(not labels[i] for i in w)}")
    overlap = {f"{a}&{b}": len(wrong[a] & wrong[b]) for a, b in combinations(wrong, 2)}
    print("  spoločné chyby:", overlap)
    common = set.intersection(*wrong.values()) if wrong else set()
    print(f"  chyby všetkých {len(wrong)} modelov: {len(common)} {sorted(common)}")
    report["overlap"] = {"errors": {k: sorted(w) for k, w in wrong.items()}, "pairwise": overlap,
                         "all": sorted(common)}
    ens = {}
    for size in (3, 5):
        for combo in combinations(s2, size):
            vote = {i: sum(s2[k][i] for k in combo) * 2 > size for i in ids}
            ens["+".join(combo)] = round(ba(vote, labels, ids), 3)
    best = sorted(ens.items(), key=lambda kv: -kv[1])[:5]
    print("  väčšina S2 (post hoc), najlepšie:", best)
    report["ensemble_posthoc"] = ens

    # kaskáda (post hoc, 10.11.2026): hybrid rozhodne; agent sa volá len pri zamietnutí hybridom
    # a môže zamietnutie zrušiť. Prínos agenta je celý v citlivosti (špecificita rovnaká 0.981).
    print("\n== kaskáda hybrid → agent pri zamietnutí (post hoc)")
    from compare_verdicts import fuse, photo_population  # noqa: E402
    recs = {r["id"]: r for r in photo_population(json.loads(CV_SIGNALS.read_text(encoding="utf-8")))[0]}
    flags = ("scene_mismatch", "no_evidence", "suspected_tampering", "uncorroborated", "worsened", "out_of_frame")
    rejected = [i for i in ids if not hyb[i]]
    reasons: dict = {}
    for i in rejected:
        res = fuse(recs[i]["signals"])
        key = "+".join(f for f in flags if getattr(res, f)) or "score_below_threshold"
        reasons.setdefault(key, {"honest": 0, "fake": 0})["honest" if labels[i] else "fake"] += 1
    print(f"  hybrid zamietol {len(rejected)}/{len(ids)} (poctivých {sum(labels[i] for i in rejected)}):", reasons)
    cascade = {"rejected": len(rejected), "rejected_honest": sum(labels[i] for i in rejected),
               "reasons": reasons, "runs": {}}
    for key, cond in (("q32", "S2"), ("q38", "S2"), ("q235", "S2"), ("ds41", "S2"), ("ds41", "S0b"), ("ds41", "M1")):
        a = run(key, cond)
        if not a:
            continue
        casc = {i: hyb[i] or a[i] for i in ids}
        rec, spec, b = balanced_accuracy(casc, labels, ids)
        row = {"recall": round(rec, 3), "spec": round(spec, 3), "ba": round(b, 3),
               "recovered_honest": sum(1 for i in rejected if a[i] and labels[i]),
               "new_fakes": sum(1 for i in rejected if a[i] and not labels[i]),
               "vs_hybrid": compare(f"kaskáda {key}/{cond} − hybrid_cv", casc, hyb, labels, ids),
               "vs_agent": compare(f"kaskáda {key}/{cond} − {key}/{cond}", casc, a, labels, ids)}
        cascade["runs"][f"{key}/{cond}"] = row
        print(f"  {key}/{cond}: recall {row['recall']} spec {row['spec']} BA {row['ba']} "
              f"(+{row['recovered_honest']} poctivých, +{row['new_fakes']} podvrhov)")
    report["cascade_posthoc"] = cascade
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nuložené {OUT.relative_to(PROJEKT)}")


if __name__ == "__main__":
    main()
