"""P40i: pomôže agentovi vyššie rozlíšenie (zoom z originálu, dlaždice 3×3)?

Porovnania proti kontrole na tom istom serveri (vLLM 0.33, tag v033), exaktný McNemar, Holm v rodine:
  S2_zoomorig − S2_v033, S2_tiles3 − S2_v033, S0b_tiles3 − S0b_v033
Navyše: vplyv verzie vLLM (S2_v033 − S2 hlavného behu na vLLM 0.11) a rozpad podľa veľkosti
odpadu podľa ručných masiek (podiel plochy na fotke „pred“: < 0.5 %, 0.5–2 %, > 2 %).
Post hoc, na tých istých 105 pároch (test sa už videl) — doplnkové.

    conda run -n projekt-base python tools/eval_agent_hires.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT / "tools"))
sys.path.insert(0, str(PROJEKT))
from compare_verdicts import decisions  # noqa: E402
from agent_judge.split import CV_SIGNALS, load_pairs  # noqa: E402
from eval_agent import holm  # noqa: E402
from eval_agent_robust import ba, compare, load  # noqa: E402

RUN = PROJEKT / "results" / "agent" / "runs" / "openai_qwen3vl32b"
GT = PROJEKT / "results" / "agent" / "grounding" / "gt"
OUT = PROJEKT / "results" / "agent" / "agent_hires.json"


def pred(name: str) -> dict | None:
    path = RUN / f"{name}.jsonl"
    return {i: r["cleaned"] for i, r in load(path).items()} if path.exists() else None


def gt_area(pair_id: str) -> float | None:
    """Podiel ručnej masky odpadu na fotke „pred“ (len páry clean_<scéna>)."""
    if not pair_id.startswith("clean_") or pair_id.startswith("clean_extra"):
        return None
    scene = pair_id.split("_")[1].split(" ")[0].split("#")[0]
    path = GT / f"{scene}.png"
    if not path.exists():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
    return float(mask.mean())


def main() -> None:
    cv_pred, labels, _ = decisions(CV_SIGNALS)
    ids = sorted(p["id"] for p in load_pairs(("photo",)) if p["split"] == "test" and p["id"] in cv_pred)
    runs = {n: pred(n) for n in ("S2", "S2_v033", "S2_zoomorig", "S2_tiles3", "S0b", "S0b_v033", "S0b_tiles3")}
    runs = {n: p for n, p in runs.items() if p and all(i in p for i in ids)}
    report: dict = {"population": len(ids), "ba": {n: round(ba(p, labels, ids), 3) for n, p in runs.items()}}
    print("BA:", report["ba"])

    print("\n== plánované (Holm v rodine)")
    fam = [compare(f"{a} − {b}", runs[a], runs[b], labels, ids)
           for a, b in (("S2_zoomorig", "S2_v033"), ("S2_tiles3", "S2_v033"), ("S0b_tiles3", "S0b_v033"))
           if a in runs and b in runs]
    for row, p in zip(fam, holm([r["p"] for r in fam])):
        row["p_holm"] = round(p, 4)
    print("  p_holm:", {r["pair"]: r["p_holm"] for r in fam})
    report["planned"] = fam
    print("\n== verzia vLLM (0.33 − 0.11)")
    report["vllm"] = [compare(f"{a} − {b}", runs[a], runs[b], labels, ids)
                      for a, b in (("S2_v033", "S2"), ("S0b_v033", "S0b")) if a in runs and b in runs]

    # rozpad podľa veľkosti odpadu: podiel uznaných poctivých upratovaní
    area = {i: gt_area(i) for i in ids if labels[i]}
    buckets = {"<0.5%": lambda a: a < 0.005, "0.5-2%": lambda a: 0.005 <= a < 0.02, ">2%": lambda a: a >= 0.02}
    report["recall_by_size"] = {}
    print("\n== uznané poctivé upratovania podľa veľkosti odpadu (ručné masky)")
    for b, test in buckets.items():
        sel = [i for i, a in area.items() if a is not None and test(a)]
        row = {"n": len(sel), "hybrid_cv": sum(cv_pred[i] for i in sel)}
        row.update({n: sum(p[i] for i in sel) for n, p in runs.items()})
        report["recall_by_size"][b] = row
        print(f"  {b:7} {row}")
    # páry, kde sa rozhodnutie zmenilo
    for a, b in (("S2_zoomorig", "S2_v033"), ("S2_tiles3", "S2_v033"), ("S0b_tiles3", "S0b_v033")):
        if a in runs and b in runs:
            diff = [(i, labels[i], runs[b][i], runs[a][i], None if area.get(i) is None else round(area[i] * 100, 2))
                    for i in ids if runs[a][i] != runs[b][i]]
            report.setdefault("changed", {})[f"{a} vs {b}"] = diff
            print(f"\n  zmenené {a} vs {b} (id, značka, pred, po, plocha %):", diff)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nuložené {OUT.relative_to(PROJEKT)}")


if __name__ == "__main__":
    main()
