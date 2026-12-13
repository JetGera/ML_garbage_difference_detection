"""Výsledné čísla zmrazenej konfigurácie — zo súborov v results/freeze/, jedným príkazom.

Prečo: do 27.09.2026 boli dočasné adresáre s priebežnými hodnoteniami vyčistené
a jednotlivé výsledky, z ktorých sa brali čísla pre prácu, zmizli. Všetko, čo ide
do textu, sa musí dať prepočítať zo súborov vnútri projektu. Tu je presne to:

    masky    results/freeze/masks/*.json     (eval_cv, 55 párov, kód 2c16e8ef45a0)
    verdikt  results/freeze/verdict/*.json   (cache signálov hybridu, populácia z fotiek)

Základom je pôvodný model na SVOJICH filtroch: filtre sa kedysi ladili pre neho
a porovnávať ho na novom nastavení by znamenalo nadhodnotiť prírastok.

    python tools/freeze_summary.py
"""
from __future__ import annotations

import json
import random
import statistics as st
import sys
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "launcher"))

FREEZE = ROOT / "results" / "freeze"
# Scény, ktoré pri rezaní dlaždíc išli do validácie (_deterministic_split, md5 názvu priečinka).
# Na ostatných 45 sa model trénoval, preto je férový stĺpec tento.
UNSEEN = {"3", "5", "10", "34", "39", "40", "44", "44#2", "46", "49"}


def ious(name: str) -> dict[str, float]:
    data = json.loads((FREEZE / "masks" / name).read_text(encoding="utf-8"))
    return {e["pair_id"]: e["pixel_metrics"]["iou"]
            for e in data["methods"][0]["entries"] if e.get("pixel_metrics")}


def paired(base: dict, new: dict) -> tuple[float, float, float, float]:
    ids = sorted(set(base) & set(new))
    d = [new[i] - base[i] for i in ids]
    rng = random.Random(0)
    boot = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    p = stats.wilcoxon([new[i] for i in ids], [base[i] for i in ids]).pvalue
    return st.mean(d), boot[250], boot[9750], p


def main() -> None:
    orig = ious("yolo26m_seg_custom_oldfilters.json")
    ship = ious("p4_mix_s0_fz.json")
    research = ious("p16_full_s0_fz.json")

    # Stĺpce 45/10 — podľa splitu DLAŽDÍC. Pôvodný model sa učil na inom splite
    # (datasets/custom/masks_for_training_yolo: 8 z týchto 10 scén má v tréningu),
    # preto sa pre neho tieto stĺpce nevypĺňajú.
    print("=== MASKY (IoU, 55 párov) ===")
    print("%-34s %8s %10s %12s" % ("", "všetky 55", "45 trén.", "10 nevid."))
    for label, v in (("pôvodný model, vlastné filtre", orig),
                     ("bez BePLi p4_mix_s0", ship),
                     ("s BePLi p16_full_s0 (predvolene)", research)):
        if v is orig:
            print("%-34s %8.4f %10s %12s" % (label, st.mean(v.values()), "—", "—"))
            continue
        seen = [x for k, x in v.items() if k not in UNSEEN]
        unseen = [x for k, x in v.items() if k in UNSEEN]
        print("%-34s %8.4f %10.4f %12.4f" % (label, st.mean(v.values()), st.mean(seen), st.mean(unseen)))
    for label, v in (("bez BePLi", ship), ("s BePLi", research)):
        d, lo, hi, p = paired(orig, v)
        print("  %s oproti pôvodnému: Δ %+.4f, 95%% IS [%.3f, %.3f], Wilcoxon p = %.2g" % (label, d, lo, hi, p))
    print("  (oba modely — hlavne na svojich tréningových scénach; férový prírastok — nižšie)")

    # Krížová validácia po scénach: každý pár hodnotí model foldu, ktorý jeho scénu nevidel.
    # P24 — recept bez BePLi, P26 — recept pôvodného modelu na tých istých foldoch.
    def held(name: str) -> dict[str, float]:
        per = json.loads((ROOT / "results" / "cv" / name).read_text(encoding="utf-8"))["per_pair"]
        return {k: v[0] for k, v in per.items()}

    ship_cv = held("scene_cv.json")
    orig_cv = held("scene_cv_orig_old.json")
    orig_cv_new = held("scene_cv_orig_new.json")
    research_cv = held("scene_cv_p16.json")
    print()
    print("=== KRÍŽOVÁ VALIDÁCIA PO SCÉNACH (scéna nebola videná modelom foldu) ===")
    for label, v in (("recept bez BePLi (P24)", ship_cv),
                     ("recept pôvodného, vlastné filtre (P26)", orig_cv),
                     ("recept pôvodného, filtre dodávky", orig_cv_new),
                     ("recept s BePLi (P27)", research_cv)):
        print("%-38s %8.4f" % (label, st.mean(v.values())))
    for label, base in (("vlastné filtre u každého", orig_cv), ("jedny filtre dodávky", orig_cv_new)):
        d, lo, hi, p = paired(base, ship_cv)
        print("  bez BePLi oproti pôvodnému, %s: Δ %+.4f, 95%% IS [%.3f, %.3f], Wilcoxon p = %.2g"
              % (label, d, lo, hi, p))
    for label, base in (("bez BePLi", ship_cv), ("pôvodnému", orig_cv)):
        d, lo, hi, p = paired(base, research_cv)
        print("  s BePLi oproti %s: Δ %+.4f, 95%% IS [%.3f, %.3f], Wilcoxon p = %.2g"
              % (label, d, lo, hi, p))

    import compare_verdicts as cv
    print()
    from launcher.hybrid_fusion import FUSION_CONFIG
    print("=== VERDIKT (populácia z fotografií), prahy %.3g / %.3g ===" % (
        FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"]))
    # Cache sú čistý prepočet P32 (25.10.2026); predchádzajúce ležia vedľa ako *_pre_p32.json.
    pb, lb, _ = cv.decisions(FREEZE / "verdict" / "signals_orig_oldfilters.json")
    ps, ls, _ = cv.decisions(FREEZE / "verdict" / "signals_p4mix0_fo2.json")
    pr16, lr16, _ = cv.decisions(FREEZE / "verdict" / "signals_p16full0.json")
    ids = sorted(set(pb) & set(ps) & set(pr16))
    for label, pr, lab in (("pôvodný model, vlastné filtre", pb, lb), ("bez BePLi p4_mix_s0", ps, ls),
                           ("s BePLi p16_full_s0 (predvolene)", pr16, lr16)):
        r, s, b = cv.balanced_accuracy(pr, lab, ids)
        print("%-34s recall %.3f  špecificita %.3f  vyváž. %.3f" % (label, r, s, b))
    for label, (pa, la), (pb2, lb2) in (("bez BePLi oproti pôvodnému", (ps, ls), (pb, lb)),
                                        ("s BePLi oproti pôvodnému", (pr16, lr16), (pb, lb)),
                                        ("s BePLi oproti bez BePLi", (pr16, lr16), (ps, ls))):
        b, c, p = cv.mcnemar([pa[i] == bool(la[i]) for i in ids], [pb2[i] == bool(lb2[i]) for i in ids])
        print("  McNemar, %s: %d : %d, p = %.3f  (n = %d)" % (label, b, c, p, len(ids)))
    print("  (hotové modely, hlavne na známych scénach)")

    # Verdikt v krížovej validácii: signály každého páru počítal model foldu, ktorý jeho
    # scénu nevidel (P25 — recept bez BePLi, P29 — recept pôvodného). Súbory *_all.json — iba páry
    # foldov, bez záznamov-zástupcov `copied_from`.
    signals_cv = ROOT / "results" / "signals_cv"
    qs, ms, _ = cv.decisions(signals_cv / "signals_p25cv_all.json")
    qo, mo, _ = cv.decisions(signals_cv / "signals_p29ocv_all.json")
    qr, mr, _ = cv.decisions(signals_cv / "signals_p28cv16_all.json")
    ids = sorted(set(qs) & set(qo) & set(qr))
    print()
    print("=== VERDIKT, KRÍŽOVÁ VALIDÁCIA PO SCÉNACH ===")
    for label, pr, lab in (("recept pôvodného (P29)", qo, mo), ("recept bez BePLi (P25)", qs, ms),
                           ("recept s BePLi (P28)", qr, mr)):
        r, s, b = cv.balanced_accuracy(pr, lab, ids)
        print("%-34s recall %.3f  špecificita %.3f  vyváž. %.3f" % (label, r, s, b))
    for label, (pa, la), (pb, lb) in (("bez BePLi oproti pôvodnému", (qs, ms), (qo, mo)),
                                      ("s BePLi oproti bez BePLi", (qr, mr), (qs, ms)),
                                      ("s BePLi oproti pôvodnému", (qr, mr), (qo, mo))):
        b, c, p = cv.mcnemar([pa[i] == bool(la[i]) for i in ids], [pb[i] == bool(lb[i]) for i in ids])
        print("  McNemar, %s: %d : %d, p = %.3f  (n = %d)" % (label, b, c, p, len(ids)))


if __name__ == "__main__":
    main()
