"""Итоговые числа замороженной конфигурации — из файлов в results/freeze/, одной командой.

Зачем: к 27.09.2026 временные каталоги с промежуточными оценками оказались очищены,
и поштучные результаты, из которых брались числа для работы, пропали. Всё, что идёт
в текст, должно пересчитываться из файлов внутри проекта. Здесь — ровно это:

  маски    results/freeze/masks/*.json     (eval_cv, 55 пар, код 2c16e8ef45a0)
  вердикт  results/freeze/verdict/*.json   (кэш сигналов гибрида, популяция из фото)

Базой служит исходная модель на СВОИХ фильтрах: фильтры когда-то настраивали под неё,
и сравнивать её на новой настройке значило бы завысить прирост.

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
# Сцены, ушедшие в валидацию при нарезке тайлов (_deterministic_split, md5 имени папки).
# На остальных 45 модель обучалась, поэтому честный столбец — этот.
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

    # Столбцы 45/10 — по сплиту ТАЙЛОВ. Исходная модель училась на другом сплите
    # (datasets/custom/masks_for_training_yolo: 8 из этих 10 сцен у неё в обучении),
    # поэтому для неё эти столбцы не заполняются.
    print("=== МАСКИ (IoU, 55 пар) ===")
    print("%-34s %8s %10s %12s" % ("", "все 55", "45 обуч.", "10 невиден."))
    for label, v in (("исходная модель, свои фильтры", orig),
                     ("без BePLi p4_mix_s0", ship),
                     ("с BePLi p16_full_s0 (по умолч.)", research)):
        if v is orig:
            print("%-34s %8.4f %10s %12s" % (label, st.mean(v.values()), "—", "—"))
            continue
        seen = [x for k, x in v.items() if k not in UNSEEN]
        unseen = [x for k, x in v.items() if k in UNSEEN]
        print("%-34s %8.4f %10.4f %12.4f" % (label, st.mean(v.values()), st.mean(seen), st.mean(unseen)))
    for label, v in (("без BePLi", ship), ("с BePLi", research)):
        d, lo, hi, p = paired(orig, v)
        print("  %s против исходной: Δ %+.4f, 95%% ИС [%.3f, %.3f], Уилкоксон p = %.2g" % (label, d, lo, hi, p))
    print("  (обе модели — в основном на своих обучающих сценах; честный прирост — ниже)")

    # Кросс-валидация по сценам: каждая пара оценена моделью фолда, не видевшей её сцену.
    # P24 — рецепт без BePLi, P26 — рецепт исходной модели на тех же фолдах.
    def held(name: str) -> dict[str, float]:
        per = json.loads((ROOT / "results" / "cv" / name).read_text(encoding="utf-8"))["per_pair"]
        return {k: v[0] for k, v in per.items()}

    ship_cv = held("scene_cv.json")
    orig_cv = held("scene_cv_orig_old.json")
    orig_cv_new = held("scene_cv_orig_new.json")
    research_cv = held("scene_cv_p16.json")
    print()
    print("=== КРОСС-ВАЛИДАЦИЯ ПО СЦЕНАМ (сцена не видена моделью фолда) ===")
    for label, v in (("рецепт без BePLi (P24)", ship_cv),
                     ("рецепт исходной, свои фильтры (P26)", orig_cv),
                     ("рецепт исходной, фильтры поставки", orig_cv_new),
                     ("рецепт с BePLi (P27)", research_cv)):
        print("%-38s %8.4f" % (label, st.mean(v.values())))
    for label, base in (("свои фильтры у каждого", orig_cv), ("одни фильтры поставки", orig_cv_new)):
        d, lo, hi, p = paired(base, ship_cv)
        print("  без BePLi против исходного, %s: Δ %+.4f, 95%% ИС [%.3f, %.3f], Уилкоксон p = %.2g"
              % (label, d, lo, hi, p))
    for label, base in (("без BePLi", ship_cv), ("исходного", orig_cv)):
        d, lo, hi, p = paired(base, research_cv)
        print("  с BePLi против %s: Δ %+.4f, 95%% ИС [%.3f, %.3f], Уилкоксон p = %.2g"
              % (label, d, lo, hi, p))

    import compare_verdicts as cv
    print()
    from launcher.hybrid_fusion import FUSION_CONFIG
    print("=== ВЕРДИКТ (популяция из фотографий), пороги %.3g / %.3g ===" % (
        FUSION_CONFIG["tau_cleaned"], FUSION_CONFIG["tau_partial"]))
    # Кэши — чистый пересчёт P32 (25.10.2026); прежние лежат рядом как *_pre_p32.json.
    pb, lb, _ = cv.decisions(FREEZE / "verdict" / "signals_orig_oldfilters.json")
    ps, ls, _ = cv.decisions(FREEZE / "verdict" / "signals_p4mix0_fo2.json")
    pr16, lr16, _ = cv.decisions(FREEZE / "verdict" / "signals_p16full0.json")
    ids = sorted(set(pb) & set(ps) & set(pr16))
    for label, pr, lab in (("исходная модель, свои фильтры", pb, lb), ("без BePLi p4_mix_s0", ps, ls),
                           ("с BePLi p16_full_s0 (по умолч.)", pr16, lr16)):
        r, s, b = cv.balanced_accuracy(pr, lab, ids)
        print("%-34s полнота %.3f  специфичность %.3f  сбаланс. %.3f" % (label, r, s, b))
    for label, (pa, la), (pb2, lb2) in (("без BePLi против исходной", (ps, ls), (pb, lb)),
                                        ("с BePLi против исходной", (pr16, lr16), (pb, lb)),
                                        ("с BePLi против без BePLi", (pr16, lr16), (ps, ls))):
        b, c, p = cv.mcnemar([pa[i] == bool(la[i]) for i in ids], [pb2[i] == bool(lb2[i]) for i in ids])
        print("  McNemar, %s: %d : %d, p = %.3f  (n = %d)" % (label, b, c, p, len(ids)))
    print("  (готовые модели, в основном на знакомых сценах)")

    # Вердикт в кросс-валидации: сигналы каждой пары считала модель фолда, не видевшая её
    # сцену (P25 — рецепт без BePLi, P29 — рецепт исходной). Файлы *_all.json — только пары
    # фолдов, без записей-заполнителей `copied_from`.
    signals_cv = ROOT / "results" / "signals_cv"
    qs, ms, _ = cv.decisions(signals_cv / "signals_p25cv_all.json")
    qo, mo, _ = cv.decisions(signals_cv / "signals_p29ocv_all.json")
    qr, mr, _ = cv.decisions(signals_cv / "signals_p28cv16_all.json")
    ids = sorted(set(qs) & set(qo) & set(qr))
    print()
    print("=== ВЕРДИКТ, КРОСС-ВАЛИДАЦИЯ ПО СЦЕНАМ ===")
    for label, pr, lab in (("рецепт исходной (P29)", qo, mo), ("рецепт без BePLi (P25)", qs, ms),
                           ("рецепт с BePLi (P28)", qr, mr)):
        r, s, b = cv.balanced_accuracy(pr, lab, ids)
        print("%-34s полнота %.3f  специфичность %.3f  сбаланс. %.3f" % (label, r, s, b))
    for label, (pa, la), (pb, lb) in (("без BePLi против исходной", (qs, ms), (qo, mo)),
                                      ("с BePLi против без BePLi", (qr, mr), (qs, ms)),
                                      ("с BePLi против исходной", (qr, mr), (qo, mo))):
        b, c, p = cv.mcnemar([pa[i] == bool(la[i]) for i in ids], [pb[i] == bool(lb[i]) for i in ids])
        print("  McNemar, %s: %d : %d, p = %.3f  (n = %d)" % (label, b, c, p, len(ids)))


if __name__ == "__main__":
    main()
