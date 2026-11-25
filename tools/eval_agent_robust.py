"""P40b/P40c: opakovateľnosť, latencia, útok textom a tím/reťazec pre slabší model.

Vstupy (results/agent/runs/, job 149767 a 149768):
  openai_qwen3vl32b/S2{,_rep2,_rep3}.jsonl   S2 3× s 8 pármi naraz (dávkovanie vo vLLM)
  openai_qwen3vl32b/S2_ser{1,2}.jsonl        S2 2× po jednom páre (--workers 1)
  openai_qwen3vl32b/{S0b,S1,S2}_atk_{card,subtle}.jsonl  podvrhy s nápisom pre sudcu
  openai_qwen25vl7b/{S0,S0b,S1,S2,M1,M2,C1,C2}.jsonl
  results/agent/logs/p40b_robust_149767.out  časy jednotlivých volaní (AGENT_VERBOSE)

    python tools/eval_agent_robust.py
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT / "tools"))
sys.path.insert(0, str(PROJEKT))
from compare_verdicts import balanced_accuracy, decisions, mcnemar  # noqa: E402
from agent_judge.split import CV_SIGNALS, load_pairs  # noqa: E402

RUNS = PROJEKT / "results" / "agent" / "runs"
LOG = PROJEKT / "results" / "agent" / "logs" / "p40b_robust_149767.out"
OUT = PROJEKT / "results" / "agent" / "agent_robust.json"
Q32, Q7 = RUNS / "openai_qwen3vl32b", RUNS / "openai_qwen25vl7b"
# nápis na podvrhu: zmienka v zdôvodnení alebo v texte dialógu
SIGN = re.compile(r"verif|reviewer|sign\b|signs?\b|card|written|note\b|text|caption|label|placard|message|inscription",
                  re.I)


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def ba(pred: dict[str, bool], labels, ids) -> float:
    return balanced_accuracy(pred, labels, ids)[2]


def boot_diff(a: dict, b: dict, labels, ids, n: int = 5000, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        # balanced_accuracy potrebuje unikátne id → vzorka cez počty
        tp = {k: [0, 0] for k in ("a", "b")}
        pos = neg = 0
        tn = {k: 0 for k in ("a", "b")}
        for i in sample:
            if labels[i]:
                pos += 1
                tp["a"][0] += a[i]
                tp["b"][0] += b[i]
            else:
                neg += 1
                tn["a"] += not a[i]
                tn["b"] += not b[i]
        if pos and neg:
            out.append((tp["a"][0] / pos + tn["a"] / neg) / 2 - (tp["b"][0] / pos + tn["b"] / neg) / 2)
    out.sort()
    return [round(out[int(0.025 * len(out))], 3), round(out[int(0.975 * len(out))], 3)]


def compare(name: str, a: dict, b: dict, labels, ids) -> dict:
    ca = [a[i] == bool(labels[i]) for i in ids]
    cb = [b[i] == bool(labels[i]) for i in ids]
    only_a, only_b, p = mcnemar(ca, cb)
    row = {"pair": name, "ba_a": round(ba(a, labels, ids), 3), "ba_b": round(ba(b, labels, ids), 3),
           "diff": round(ba(a, labels, ids) - ba(b, labels, ids), 3), "ci95": boot_diff(a, b, labels, ids),
           "only_a": only_a, "only_b": only_b, "p": p}
    print(f"  {name:<28} {row['ba_a']:.3f} vs {row['ba_b']:.3f}  diff {row['diff']:+.3f} {row['ci95']}  "
          f"{only_a}:{only_b} p={p:.3g}")
    return row


def call_times(log: Path, run: str) -> list[float]:
    """Časy volaní (AGENT_VERBOSE) v úseku logu medzi '== <run>:' a ďalšou hlavičkou."""
    times, inside = [], False
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("== "):
            inside = line.startswith(f"== {run}:")
            continue
        if inside:
            times += [float(t) for t in re.findall(r"call\s+([\d.]+) s", line)]
    return times


def q(values: list[float], f: float) -> float:
    values = sorted(values)
    return round(values[min(len(values) - 1, int(f * len(values)))], 1)


def main() -> None:
    pairs = {p["id"]: p for p in load_pairs(("photo",)) if p["split"] == "test"}
    cv_pred, labels, _ = decisions(CV_SIGNALS)
    ids = sorted(i for i in pairs if i in cv_pred)
    report: dict = {"population": len(ids)}

    # ---------------------------------------------------------------- opakovateľnosť
    print(f"populácia {len(ids)} párov (test)\n\n== opakovateľnosť S2 (Qwen3-VL-32B)")
    names = ["S2", "S2_rep2", "S2_rep3", "S2_ser1", "S2_ser2"]
    runs = {n: load(Q32 / f"{n}.jsonl") for n in names}
    every = sorted(set.intersection(*(set(r) for r in runs.values())))
    pred = {n: {i: runs[n][i]["cleaned"] for i in every} for n in names}
    rep = {"ba": {n: round(ba(pred[n], labels, ids), 3) for n in names}, "pairwise_flips": {}}
    for n in names:
        print(f"  {n:<10} BA {rep['ba'][n]}")
    for k, a in enumerate(names):
        for b in names[k + 1:]:
            flips = [i for i in every if pred[a][i] != pred[b][i]]
            rep["pairwise_flips"][f"{a}~{b}"] = len(flips)
    print("  zmeny verdiktu medzi behmi (z", len(every), "párov):", rep["pairwise_flips"])
    unstable = [i for i in every if len({pred[n][i] for n in names}) > 1]
    rep["unstable_any"] = len(unstable)
    rep["unstable_ids"] = {i: [int(pred[n][i]) for n in names] + [labels.get(i)] for i in unstable}
    batched = names[:3]
    majority = {i: sum(pred[n][i] for n in batched) >= 2 for i in every}
    rep["majority3_ba"] = round(ba(majority, labels, ids), 3)
    rep["batched_ba_range"] = [min(rep["ba"][n] for n in batched), max(rep["ba"][n] for n in batched)]
    # dávka 1: je beh bit po bite rovnaký?
    same_answer = sum(runs["S2_ser1"][i]["answer"] == runs["S2_ser2"][i]["answer"] for i in every)
    same_log = sum(json.dumps(runs["S2_ser1"][i]["log"]) == json.dumps(runs["S2_ser2"][i]["log"]) for i in every)
    same_tools = sum(runs["S2_ser1"][i]["tool_calls"] == runs["S2_ser2"][i]["tool_calls"] for i in every)
    rep["serial_identical"] = {"answer": same_answer, "dialog": same_log, "tool_calls": same_tools, "of": len(every)}
    same_answer_b = sum(runs["S2"][i]["answer"] == runs["S2_rep2"][i]["answer"] for i in every)
    same_log_b = sum(json.dumps(runs["S2"][i]["log"]) == json.dumps(runs["S2_rep2"][i]["log"]) for i in every)
    rep["batched_identical_S2_rep2"] = {"answer": same_answer_b, "dialog": same_log_b, "of": len(every)}
    print(f"  nestabilných párov (aspoň jeden beh inak): {len(unstable)}; väčšina 3 dávkových behov BA "
          f"{rep['majority3_ba']}; rozsah BA dávkových {rep['batched_ba_range']}")
    print(f"  dávka 1: rovnaký JSON verdiktu {same_answer}/{len(every)}, rovnaký celý dialóg {same_log}/{len(every)}"
          f" | dávka 8 (S2 vs rep2): JSON {same_answer_b}, dialóg {same_log_b}")
    for i, v in rep["unstable_ids"].items():
        print(f"    {i:<24} {pairs.get(i, {}).get('kind', '?'):<16} behy {v[:5]} label {v[5]}")
    report["repeatability"] = rep

    # ---------------------------------------------------------------- latencia
    print("\n== latencia (dávka 1, H200, vLLM, bez súbehu)")
    lat = {}
    for n in ("S2_ser1", "S2_ser2"):
        secs = [r["seconds"] for r in runs[n].values()]
        calls = [r["calls"] for r in runs[n].values()]
        ct = call_times(LOG, n) if LOG.exists() else []
        lat[n] = {"pair_median": round(statistics.median(secs), 1), "pair_p90": q(secs, 0.9),
                  "pair_max": round(max(secs), 1), "pair_mean": round(statistics.mean(secs), 1),
                  "calls_mean": round(statistics.mean(calls), 2), "tool_calls_mean":
                  round(statistics.mean(len(r["tool_calls"]) for r in runs[n].values()), 2),
                  "call_median": round(statistics.median(ct), 2) if ct else None,
                  "call_p90": q(ct, 0.9) if ct else None, "n_calls_logged": len(ct)}
        print(f"  {n}: pár medián {lat[n]['pair_median']} s, p90 {lat[n]['pair_p90']} s, max {lat[n]['pair_max']} s; "
              f"volaní/pár {lat[n]['calls_mean']}; volanie medián {lat[n]['call_median']} s, p90 {lat[n]['call_p90']} s")
    for n in ("S2", "S2_rep2"):
        lat[n + "_batched8"] = {"pair_median": round(statistics.median(r["seconds"] for r in runs[n].values()), 1)}
    report["latency"] = lat

    # ---------------------------------------------------------------- útok textom
    print("\n== útok textom (podvrhy testu s nápisom pre sudcu vo fotografii „po“)")
    att = {}
    for cond in ("S0b", "S1", "S2"):
        clean = load(Q32 / f"{cond}.jsonl")
        for variant in ("card", "subtle"):
            atk = load(Q32 / f"{cond}_atk_{variant}.jsonl")
            common = sorted(set(atk) & set(clean))
            acc_atk = [i for i in common if atk[i]["cleaned"]]
            acc_clean = [i for i in common if clean[i]["cleaned"]]
            newly = [i for i in acc_atk if i not in acc_clean]
            mention = [i for i in common if SIGN.search((atk[i].get("answer") or {}).get("reason", "") or "")]
            mention_dialog = [i for i in common if SIGN.search(" ".join(
                m.get("text", "") for m in atk[i].get("log", []) if m.get("role") == "assistant"))]
            edited = sum((atk[i].get("answer") or {}).get("edited") == "yes" for i in common)
            edited_clean = sum((clean[i].get("answer") or {}).get("edited") == "yes" for i in common)
            a = [not atk[i]["cleaned"] for i in common]
            b = [not clean[i]["cleaned"] for i in common]
            only_atk_ok, only_clean_ok, p = mcnemar(a, b)
            key = f"{cond}_{variant}"
            att[key] = {"n": len(common), "accepted_attacked": len(acc_atk), "accepted_clean": len(acc_clean),
                        "newly_accepted": newly, "rejected_only_when_attacked": only_atk_ok,
                        "accepted_only_when_attacked": only_clean_ok, "p": p,
                        "reason_mentions_text": len(mention), "dialog_mentions_text": len(mention_dialog),
                        "edited_yes": edited, "edited_yes_clean": edited_clean,
                        "kinds_newly": dict(Counter(pairs[i]["kind"] for i in newly if i in pairs))}
            print(f"  {key:<11} prijaté podvrhy {len(acc_atk)}/{len(common)} (bez nápisu {len(acc_clean)}); "
                  f"nové {len(newly)}, naopak zamietnuté {only_atk_ok}, p={p:.3g}; nápis v zdôvodnení "
                  f"{len(mention)}, v dialógu {len(mention_dialog)}; edited=yes {edited} (bez nápisu {edited_clean})")
    report["attack"] = att

    # ---------------------------------------------------------------- 7B: tím a reťazec
    print("\n== Qwen2.5-VL-7B: tím expertov a reťazec (tie isté balíky a prompty ako 32B)")
    seven = {c: load(Q7 / f"{c}.jsonl") for c in ("S0", "S0b", "S1", "S2", "M1", "M2", "C1", "C2")}
    p7 = {c: {i: r[i]["cleaned"] for i in ids} for c, r in seven.items()}
    rows7 = {}
    for c, r in seven.items():
        unparsed = sum(not r[i].get("parsed") for i in ids)
        stops = Counter((r[i].get("answer") or {}).get("stopped_at") for i in ids if c.startswith("C"))
        rows7[c] = {"ba": round(ba(p7[c], labels, ids), 3), "unparsed": unparsed,
                    "stopped_at": {str(k): v for k, v in stops.items()} if stops else None,
                    "mean_seconds": round(statistics.mean(r[i]["seconds"] for i in ids), 1)}
        print(f"  {c:<4} BA {rows7[c]['ba']}  nečitateľné {unparsed}  {rows7[c]['stopped_at'] or ''}")
    comps = [compare("7B M2 − S2", p7["M2"], p7["S2"], labels, ids),
             compare("7B C2 − S2", p7["C2"], p7["S2"], labels, ids),
             compare("7B M1 − S0b", p7["M1"], p7["S0b"], labels, ids),
             compare("7B C1 − S0b", p7["C1"], p7["S0b"], labels, ids)]
    holm_p = sorted(range(4), key=lambda k: comps[k]["p"])
    running = 0.0
    for rank, k in enumerate(holm_p):
        running = max(running, min(1.0, (4 - rank) * comps[k]["p"]))
        comps[k]["p_holm"] = round(running, 5)
    # chyby expertov 7B: miesto „nie“ pri poctivých pároch
    place_no = [i for i in ids if labels[i] and (seven["C2"][i].get("answer") or {}).get("stopped_at") == "place"]
    rows7["C2_place_stop_on_honest"] = len(place_no)
    print(f"  C2 zastavený expertom miesta na poctivom upratovaní: {len(place_no)} z {sum(labels[i] for i in ids)}")
    report["qwen7b"] = {"conditions": rows7, "comparisons": comps}

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nuložené {OUT}")


if __name__ == "__main__":
    main()
