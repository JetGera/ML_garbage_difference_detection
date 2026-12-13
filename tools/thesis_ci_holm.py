"""Intervaly spoľahlivosti, Holmova korekcia a porovnanie prahov pre kapitolu 6 — z tých istých cache.

Dopĺňa `thesis_verdict_numbers.py` (bodové odhady a McNemarove testy) o tri veci:

1. 95 % intervaly: Wilsonov interval pre citlivosť a špecificitu (podiel z malého počtu,
   napr. 58 z 59), stratifikovaný bootstrap pre vyváženú presnosť (10 000 opakovaní,
   kladné a záporné dvojice sa prevzorkúvajú zvlášť, aby ostal ich pomer).
2. Holmovu–Bonferroniho korekciu McNemarových testov po rodinách: modely medzi sebou
   (hotové a krížová validácia zvlášť) a človek proti systému.
3. Pôvodné prahy 0,15 / 0,075 proti súčasným 0,265 / 0,125 na hotovom modeli aj v krížovej
   validácii: vyvážená presnosť a dvojice, ktorým sa zmenil výsledok.

    python tools/thesis_ci_holm.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

import compare_verdicts as cv  # noqa: E402
import eval_human_baseline as hb  # noqa: E402
import thesis_verdict_numbers as tv  # noqa: E402
from launcher.hybrid_fusion import FUSION_CONFIG  # noqa: E402

OUT = _PROJEKT / "results" / "freeze" / "verdict" / "ci_holm.json"
Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return centre - half, centre + half


def bootstrap_ba(pred: dict, labels: dict, ids: list, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    pos = [pred[i] for i in ids if labels[i] == 1]
    neg = [not pred[i] for i in ids if labels[i] == 0]
    values = []
    for _ in range(reps):
        r = sum(rng.choice(pos) for _ in pos) / len(pos)
        s = sum(rng.choice(neg) for _ in neg) / len(neg)
        values.append((r + s) / 2)
    values.sort()
    return values[int(0.025 * reps)], values[int(0.975 * reps) - 1]


def holm(pvalues: dict) -> dict:
    """Holmom upravené p-hodnoty (monotónne, orezané na 1)."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def summary(pred: dict, labels: dict, ids: list) -> dict:
    pos = [i for i in ids if labels[i] == 1]
    neg = [i for i in ids if labels[i] == 0]
    tp = sum(pred[i] for i in pos)
    tn = sum(not pred[i] for i in neg)
    lo_b, hi_b = bootstrap_ba(pred, labels, ids)
    return {
        "sensitivity": [tp, len(pos), tp / len(pos), *wilson(tp, len(pos))],
        "specificity": [tn, len(neg), tn / len(neg), *wilson(tn, len(neg))],
        "balanced": [(tp / len(pos) + tn / len(neg)) / 2, lo_b, hi_b],
    }


def main() -> None:
    out: dict = {"thresholds": [FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"]]}
    dec = {k: cv.decisions(v) for k, v in tv.SETS.items()}
    ids = sorted(set.intersection(*[set(d[0]) for d in dec.values()]))
    print("prahy:", out["thresholds"], " párov:", len(ids))

    out["intervals"] = {}
    for name, (pred, labels, _) in dec.items():
        s = summary(pred, labels, ids)
        out["intervals"][name] = s
        se, sp, ba = s["sensitivity"], s["specificity"], s["balanced"]
        print(f"{name:20s} citlivosť {se[0]}/{se[1]} = {se[2]:.3f} [{se[3]:.3f}; {se[4]:.3f}]  "
              f"špecificita {sp[0]}/{sp[1]} = {sp[2]:.3f} [{sp[3]:.3f}; {sp[4]:.3f}]  "
              f"vyvážená {ba[0]:.3f} [{ba[1]:.3f}; {ba[2]:.3f}]")

    def mc(a: str, b: str, pool: list) -> tuple[int, int, float]:
        (pa, la, _), (pb, lb, _) = dec[a], dec[b]
        return cv.mcnemar([pa[i] == bool(la[i]) for i in pool], [pb[i] == bool(lb[i]) for i in pool])

    out["holm"] = {}
    families = {
        "hotové modely": [p for p in tv.PAIRS if "hotový" in p[0]],
        "krížová validácia": [p for p in tv.PAIRS if "CV" in p[0]],
    }
    for family, pairs in families.items():
        raw = {f"{a} | {b}": mc(a, b, ids) for a, b in pairs}
        adj = holm({k: v[2] for k, v in raw.items()})
        out["holm"][family] = {k: {"counts": [raw[k][0], raw[k][1]], "p": raw[k][2], "p_holm": adj[k]} for k in raw}
        print(f"\nHolm — {family}:")
        for k in raw:
            print(f"  {k:40s} {raw[k][0]} : {raw[k][1]}  p = {raw[k][2]:.3f}  p_Holm = {adj[k]:.3f}")

    # Človek proti systému: každý hodnotiteľ je vlastná rodina troch porovnaní.
    keys = json.loads(hb.KEY.read_text(encoding="utf-8"))
    k2i = {v: k for k, v in keys.items()}
    hb_dir = _PROJEKT / "results" / "human_baseline"
    v1 = max(hb.load_db_dir(hb_dir / "archive_v1" / "db").values(), key=len)
    v2 = hb.load_db_dir(hb_dir / "db_v2")
    raw_h = {"autor v1": v1, "autor v2": v2.pop(tv.AUTHOR_V2)}
    for n, (_, ans) in enumerate(sorted(v2.items()), 1):
        raw_h[f"nezávislý {n}"] = ans
    labels = dec["s BePLi, CV"][1]
    out["holm"]["človek proti systému"] = {}
    for tag, ans in raw_h.items():
        human = {k2i[k]: hb.accepted(a) for k, a in ans.items() if k in k2i}
        hids = [i for i in ids if i in human]
        s = summary(human, labels, hids)
        out["intervals"][f"človek: {tag}"] = s
        ba = s["balanced"]
        print(f"\n{tag}: vyvážená {ba[0]:.3f} [{ba[1]:.3f}; {ba[2]:.3f}] (n = {len(hids)})")
        raw = {}
        for other in ("s BePLi, hotový", "s BePLi, CV", "bez BePLi, CV"):
            po, lo, _ = dec[other]
            raw[other] = cv.mcnemar([human[i] == bool(labels[i]) for i in hids], [po[i] == bool(lo[i]) for i in hids])
        adj = holm({k: v[2] for k, v in raw.items()})
        out["holm"]["človek proti systému"][tag] = {k: {"counts": [raw[k][0], raw[k][1]], "p": raw[k][2],
                                                       "p_holm": adj[k]} for k in raw}
        for k in raw:
            print(f"  proti {k:18s} {raw[k][0]} : {raw[k][1]}  p = {raw[k][2]:.4f}  p_Holm = {adj[k]:.4f}")

    # Pôvodné a súčasné prahy na tých istých signáloch.
    out["thresholds_compare"] = {}
    saved = FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"]
    for name in ("s BePLi, hotový", "s BePLi, CV"):
        rows = {}
        for label, taus in (("pôvodné", (0.15, 0.075)), ("súčasné", saved)):
            FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"] = taus
            pred, lab, _ = cv.decisions(tv.SETS[name])
            rows[label] = (pred, lab)
        FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"] = saved
        common = sorted(set(rows["pôvodné"][0]) & set(rows["súčasné"][0]) & set(ids))
        res = {}
        for label, (pred, lab) in rows.items():
            r, s, b = cv.balanced_accuracy(pred, lab, common)
            res[label] = {"sensitivity": r, "specificity": s, "balanced": b}
        old, new = rows["pôvodné"][0], rows["súčasné"][0]
        lab = rows["súčasné"][1]
        lost = [i for i in common if lab[i] == 1 and old[i] and not new[i]]
        gained_neg = [i for i in common if lab[i] == 0 and old[i] and not new[i]]
        res["poctivé stratené"] = lost
        res["podvrhy už neprejdú"] = gained_neg
        out["thresholds_compare"][name] = res
        print(f"\n{name}: pôvodné vyvážená {res['pôvodné']['balanced']:.3f} "
              f"(citl. {res['pôvodné']['sensitivity']:.3f}, šp. {res['pôvodné']['specificity']:.3f}) → "
              f"súčasné {res['súčasné']['balanced']:.3f} "
              f"(citl. {res['súčasné']['sensitivity']:.3f}, šp. {res['súčasné']['specificity']:.3f}); "
              f"poctivé stratené {len(lost)} {lost}, podvrhy už neprejdú {len(gained_neg)} {gained_neg}")

    # Podvrhy s výsledkom „čiastočne upratané“ (rátajú sa ako odmietnuté, dostali by časť bodov).
    out["partial_forgeries"] = {}
    for name in ("s BePLi, hotový", "s BePLi, CV"):
        records, _, _ = cv.photo_population(json.loads(Path(tv.SETS[name]).read_text(encoding="utf-8")))
        hits = [r["id"] for r in records if r.get("signals") and not r.get("error") and r["label"] == 0
                and r.get("kind") in cv.NEG_KINDS and r["id"] in ids and cv.fuse(r["signals"]).verdict == "partially_cleaned"]
        out["partial_forgeries"][name] = hits
        print(f"{name}: podvrhy „čiastočne upratané“ {len(hits)} {hits}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nzapísané: {OUT.relative_to(_PROJEKT)}")


if __name__ == "__main__":
    main()
