"""P40: vyhodnotenie agentného sudcu proti hybridu a medzi podmienkami.

Populácia: páry z fotografií (hybrid_population.photo_population, bez generovaných), len
zvolený split (predvolene test = foldy mimo dev foldu 3). Generované „po“ sa hodnotia zvlášť.

Porovnania (McNemar, exaktný; Holm v rámci každej rodiny porovnaní):
  hybrid_cv      fuse() na signals_p28cv16_all.json — modely foldov, scénu nevideli (férové)
  hybrid_freeze  fuse() na freeze/verdict/signals_p16full0.json — dodávaný model
  S0 toho istého modelu — čo pridáva prompt / agent oproti jednému volaniu
  P21            pôvodný beh Qwen2.5-VL-7B (results/forensics/vlm_qwen25vl7b.json), ak --p21

    python tools/eval_agent.py                         # všetky behy v results/agent/runs
    python tools/eval_agent.py --split dev
    python tools/eval_agent.py results/agent/runs/gemini_*/S2.jsonl --p21
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT / "tools"))
sys.path.insert(0, str(PROJEKT))
from compare_verdicts import balanced_accuracy, decisions, mcnemar  # noqa: E402
from agent_judge.split import CV_SIGNALS, load_pairs  # noqa: E402

RUNS = PROJEKT / "results" / "agent" / "runs"
FREEZE = PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
P21 = PROJEKT / "results" / "forensics" / "vlm_qwen25vl7b.json"
OUT = PROJEKT / "results" / "agent" / "agent_eval.json"


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [1.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def load_run(path: Path) -> tuple[str, list[dict]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return f"{path.parent.name}/{path.stem}", records


def p21_run() -> tuple[str, list[dict]]:
    data = json.loads(P21.read_text(encoding="utf-8"))
    out = []
    for r in data["results"]:
        p = r.get("parsed") or {}
        cleaned = p.get("same_place") == "yes" and p.get("litter_before") == "yes" and p.get("litter_after") == "none"
        out.append({"id": r["id"], "cleaned": bool(cleaned), "parsed": bool(p), "answer": p,
                    "condition": "S0", "tool_calls": []})
    return "P21_qwen25vl7b_hf/S0", out


def summarize(name: str, records: list[dict], ids: list[str], labels: dict, kinds: dict,
              baselines: dict[str, dict[str, bool]]) -> dict:
    by_id = {r["id"]: r for r in records}
    have = [i for i in ids if i in by_id]
    pred = {i: by_id[i]["cleaned"] for i in have}
    recall, spec, ba = balanced_accuracy(pred, labels, have)
    row = {"run": name, "n": len(have), "missing": len(ids) - len(have),
           "recall": round(recall, 3), "spec": round(spec, 3), "ba": round(ba, 3),
           "unparsed": sum(not by_id[i].get("parsed") for i in have)}
    rule = {i: by_id[i].get("cleaned_rule") for i in have}
    if all(v is not None for v in rule.values()) and have:
        row["ba_rule"] = round(balanced_accuracy(rule, labels, have)[2], 3)
    # prijatie podľa druhu (pre negatíva = podiel prijatých podvrhov)
    accept = Counter()
    total = Counter()
    for i in have:
        total[kinds[i]] += 1
        accept[kinds[i]] += int(pred[i])
    row["accepted_by_kind"] = {k: f"{accept[k]}/{total[k]}" for k in sorted(total)}
    calls = [len(by_id[i].get("tool_calls", [])) for i in have]
    row["mean_tool_calls"] = round(sum(calls) / max(len(calls), 1), 2)
    usage = Counter(c.split(":")[-1] for i in have for c in by_id[i].get("tool_calls", []))
    row["tool_usage"] = dict(usage.most_common())
    row["mean_seconds"] = round(sum(by_id[i].get("seconds", 0) for i in have) / max(len(have), 1), 1)
    tok = Counter()
    for i in have:
        tok.update({k: v for k, v in (by_id[i].get("tokens") or {}).items() if isinstance(v, (int, float))})
    row["mean_tokens"] = {k: round(v / max(len(have), 1)) for k, v in tok.items() if "count" in k.lower() or "tokens" in k}
    row["model_version"] = sorted({by_id[i].get("model_version", "") for i in have} - {""})
    row["code_hash"] = sorted({by_id[i].get("code_hash", "") for i in have} - {""})
    correct = [pred[i] == bool(labels[i]) for i in have]
    row["vs"] = {}
    for bname, bpred in baselines.items():
        common = [i for i in have if i in bpred]
        a = [pred[i] == bool(labels[i]) for i in common]
        b = [bpred[i] == bool(labels[i]) for i in common]
        only_agent, only_base, p = mcnemar(a, b)
        row["vs"][bname] = {"n": len(common), "only_this": only_agent, "only_baseline": only_base, "p": p,
                            "agree": round(sum(pred[i] == bpred[i] for i in common) / max(len(common), 1), 3)}
    row["_correct"] = dict(zip(have, correct))
    return row


def generated_report(records: list[dict]) -> dict:
    gen = [r for r in records if r.get("population") == "generated"]
    if not gen:
        return {}
    return {"n": len(gen), "accepted": sum(r["cleaned"] for r in gen),
            "flagged_edited": sum((r.get("answer") or {}).get("edited") == "yes" for r in gen)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="test")
    parser.add_argument("--p21", action="store_true", help="pridať pôvodný beh P21 ako riadok")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    pairs = {p["id"]: p for p in load_pairs(("photo",))
             if args.split == "all" or p["split"] == args.split}
    cv_pred, labels, note = decisions(CV_SIGNALS)
    fr_pred, _, _ = decisions(FREEZE)
    ids = sorted(i for i in pairs if i in cv_pred and i in fr_pred)
    kinds = {i: pairs[i]["kind"] for i in ids}
    print(f"populácia: {len(ids)} párov ({args.split}; kladných {sum(labels[i] for i in ids)}) | {note}")

    hybrid_rows = {}
    for hname, hpred in (("hybrid_cv", cv_pred), ("hybrid_freeze", fr_pred)):
        r, s, b = balanced_accuracy(hpred, labels, ids)
        acc = Counter(kinds[i] for i in ids if hpred[i])
        tot = Counter(kinds[i] for i in ids)
        hybrid_rows[hname] = {"recall": round(r, 3), "spec": round(s, 3), "ba": round(b, 3),
                              "accepted_by_kind": {k: f"{acc[k]}/{tot[k]}" for k in sorted(tot)}}

    paths = args.runs or sorted(RUNS.glob("*/*.jsonl"))
    loaded = [load_run(p) for p in paths]
    if args.p21:
        loaded.insert(0, p21_run())
    s0_by_model = {name.split("/")[0]: {r["id"]: r["cleaned"] for r in recs}
                   for name, recs in loaded if name.endswith("/S0")}

    rows = []
    for name, records in loaded:
        baselines = {"hybrid_cv": cv_pred, "hybrid_freeze": fr_pred}
        model = name.split("/")[0]
        if model in s0_by_model and not name.endswith("/S0"):
            baselines["S0_same_model"] = s0_by_model[model]
        row = summarize(name, records, ids, labels, kinds, baselines)
        row["generated"] = generated_report(records)
        rows.append(row)

    for family in ("hybrid_cv", "S0_same_model"):
        idx = [k for k, r in enumerate(rows) if family in r["vs"] and r["vs"][family]["n"]]
        for k, adj in zip(idx, holm([rows[k]["vs"][family]["p"] for k in idx])):
            rows[k]["vs"][family]["p_holm"] = adj

    print(f"\n{'beh':<44} {'n':>4} {'recall':>6} {'spec':>6} {'BA':>6} {'BA_rule':>7} {'tools':>5} "
          f"{'vs hyb_cv (b:c, p_holm)':>24}")
    for hname, h in hybrid_rows.items():
        print(f"{hname:<44} {len(ids):>4} {h['recall']:>6} {h['spec']:>6} {h['ba']:>6}")
    for row in rows:
        v = row["vs"]["hybrid_cv"]
        print(f"{row['run']:<44} {row['n']:>4} {row['recall']:>6} {row['spec']:>6} {row['ba']:>6} "
              f"{row.get('ba_rule', ''):>7} {row['mean_tool_calls']:>5} "
              f"{v['only_this']:>4}:{v['only_baseline']:<3} {v.get('p_holm', v['p']):.3g}")
    print("\nprijaté podľa druhu (negatíva = prijaté podvrhy):")
    for name, h in [*hybrid_rows.items(), *((r["run"], r) for r in rows)]:
        print(f"  {name:<44} {h['accepted_by_kind']}")
    gen = [(r["run"], r["generated"]) for r in rows if r["generated"]]
    if gen:
        print("\ngenerované „po“ (útok):")
        for name, g in gen:
            print(f"  {name:<44} prijaté {g['accepted']}/{g['n']}, označené ako upravené {g['flagged_edited']}/{g['n']}")

    for row in rows:
        row.pop("_correct", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "n": len(ids), "population_note": note,
                                    "hybrid": hybrid_rows, "runs": rows}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
