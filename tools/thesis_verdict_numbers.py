"""Všetky čísla verdiktu pre kapitolu 8 z kanonických cache — jedným príkazom.

Hotové modely z `results/freeze/verdict/`, krížová validácia z `results/signals_cv/*_all.json`,
človek z `results/human_baseline/archive_v1/db/` (prvý prechod, autor práce) a `db_v2/`
(druhá verzia stránky, pevné pravidlo), VLM z `results/forensics/`. Fúzia a prahy z aktuálneho
`launcher/hybrid_fusion.py`.

    python tools/thesis_verdict_numbers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

import compare_verdicts as cv  # noqa: E402
import eval_forensics as ef  # noqa: E402
import eval_human_baseline as hb  # noqa: E402
from launcher.hybrid_fusion import FUSION_CONFIG, fuse  # noqa: E402

F = _PROJEKT / "results" / "freeze" / "verdict"
C = _PROJEKT / "results" / "signals_cv"
SETS = {
    "s BePLi, hotový": F / "signals_p16full0.json",
    "bez BePLi, hotový": F / "signals_p4mix0_fo2.json",
    "pôvodný, hotový": F / "signals_orig_oldfilters.json",
    "s BePLi, CV": C / "signals_p28cv16_all.json",
    "bez BePLi, CV": C / "signals_p25cv_all.json",
    "pôvodný, CV": C / "signals_p29ocv_all.json",
}
GEN6 = ["clean_1", "clean_17", "clean_3", "clean_extra_65", "clean_extra_66", "not_cleaned_real_68"]
AUTHOR_V2 = "local-mnw8y83d"  # autor práce; ostatní hodnotitelia v db_v2 sú nezávislí
PAIRS = [("s BePLi, hotový", "pôvodný, hotový"), ("s BePLi, hotový", "bez BePLi, hotový"),
         ("bez BePLi, hotový", "pôvodný, hotový"), ("s BePLi, CV", "bez BePLi, CV"),
         ("s BePLi, CV", "pôvodný, CV"), ("bez BePLi, CV", "pôvodný, CV")]


def main() -> None:
    print("prahy:", FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"])
    dec = {k: cv.decisions(v) for k, v in SETS.items()}
    ids = sorted(set.intersection(*[set(d[0]) for d in dec.values()]))
    print("párov:", len(ids))
    for k, (p, l, _) in dec.items():
        r, s, b = cv.balanced_accuracy(p, l, ids)
        print(f"{k:20s} citlivosť {r:.3f}  špecificita {s:.3f}  vyvážená {b:.3f}")

    def mc(a, b, pool):
        (pa, la), (pb, lb) = a, b
        return cv.mcnemar([pa[i] == bool(la[i]) for i in pool], [pb[i] == bool(lb[i]) for i in pool])

    for a, b in PAIRS:
        x, y, p = mc(dec[a][:2], dec[b][:2], ids)
        print(f"McNemar {a} proti {b}: {x} : {y}, p = {p:.3f}")

    keys = json.loads(hb.KEY.read_text(encoding="utf-8"))
    k2i = {v: k for k, v in keys.items()}
    hb_dir = _PROJEKT / "results" / "human_baseline"
    v1 = max(hb.load_db_dir(hb_dir / "archive_v1" / "db").values(), key=len)
    v2 = hb.load_db_dir(hb_dir / "db_v2")
    raw = {"autor v1": v1, "autor v2": v2.pop(AUTHOR_V2)}
    for n, (lab, ans) in enumerate(sorted(v2.items()), 1):
        raw[f"nezávislý {n}"] = ans
    human_runs = {tag: {k2i[k]: hb.accepted(a) for k, a in ans.items() if k in k2i} for tag, ans in raw.items()}
    reasons = {tag: {k2i[k]: a.get("reason") for k, a in ans.items() if k in k2i} for tag, ans in raw.items()}
    v2_tags = [t for t in human_runs if t != "autor v1"]
    if len(v2_tags) >= 2:  # väčšina hodnotiteľov verzie 2, remíza = neuznať
        common = set.intersection(*[set(human_runs[t]) for t in v2_tags])
        human_runs["väčšina v2"] = {i: sum(human_runs[t][i] for t in v2_tags) * 2 > len(v2_tags) for i in common}
    labels = dec["s BePLi, CV"][1]
    for tag, human in human_runs.items():
        hids = [i for i in ids if i in human]
        r, s, b = cv.balanced_accuracy(human, labels, hids)
        print(f"{tag:20s} citlivosť {r:.3f}  špecificita {s:.3f}  vyvážená {b:.3f}  (n = {len(hids)})")
        for other in ("s BePLi, hotový", "s BePLi, CV", "bez BePLi, CV"):
            x, y, p = mc((human, labels), dec[other][:2], hids)
            print(f"  McNemar {tag} proti {other}: {x} : {y}, p = {p:.4f}")
        wrong = [i for i in hids if human[i] != bool(labels[i])]
        print("  zle:", ", ".join(f"{i}({reasons.get(tag, {}).get(i) or '-'})" for i in wrong))
        print(f"  generované „po\": uznal {sum(human.get(g, False) for g in GEN6)}/6")

    def kappa(a, b, pool):
        agree = sum(a[i] == b[i] for i in pool) / len(pool)
        pa, pb = sum(a[i] for i in pool) / len(pool), sum(b[i] for i in pool) / len(pool)
        pe = pa * pb + (1 - pa) * (1 - pb)
        return agree, (agree - pe) / (1 - pe)

    tags = [t for t in human_runs if t != "väčšina v2"]
    for i, a in enumerate(tags):
        for b in tags[i + 1:]:
            pool = [x for x in ids if x in human_runs[a] and x in human_runs[b]]
            agree, k = kappa(human_runs[a], human_runs[b], pool)
            x, y, p = mc((human_runs[a], labels), (human_runs[b], labels), pool)
            print(f"{a} a {b}: zhoda {agree:.3f} ({sum(human_runs[a][j] == human_runs[b][j] for j in pool)}/{len(pool)}), "
                  f"Cohenova kappa {k:.3f}; McNemar {x} : {y}, p = {p:.3f}")

    pairs = json.loads((_PROJEKT / "results" / "forensics" / "pairs.json").read_text(encoding="utf-8"))
    res = {r["id"]: r for r in json.loads((_PROJEKT / "results" / "forensics" / "vlm_qwen25vl7b.json")
                                         .read_text(encoding="utf-8"))["results"]}
    photo = [p for p in pairs if p["population"] == "photo" and p["id"] in res]
    vlm = {p["id"]: ef.vlm_verdict(res[p["id"]]["parsed"], False) for p in photo}
    lab = {p["id"]: p["label"] for p in photo}
    hyb = dec["s BePLi, hotový"][0]
    vids = sorted(i for i in vlm if i in hyb)
    x, y, p = cv.mcnemar([hyb[i] == bool(lab[i]) for i in vids], [vlm[i] == bool(lab[i]) for i in vids])
    print(f"VLM vyvážená {cv.balanced_accuracy(vlm, lab, vids)[2]:.3f}; hybrid s BePLi proti VLM: {x} : {y}, p = {p:.2g}")

    gen = GEN6
    for name in ("s BePLi, hotový", "bez BePLi, hotový", "pôvodný, hotový"):
        recs = {r["id"]: r for r in json.loads(SETS[name].read_text(encoding="utf-8")) if r.get("signals")}
        out = [fuse(recs[g]["signals"]) for g in gen if g in recs]
        print(f"generované „po\", {name}: upratané {sum(f.verdict == 'cleaned' for f in out)}/{len(out)}, "
              f"skóre {min(f.score for f in out):.2f}–{max(f.score for f in out):.2f}")


if __name__ == "__main__":
    main()
