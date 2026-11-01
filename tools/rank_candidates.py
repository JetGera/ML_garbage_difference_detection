"""Отбор кандидатов по ДВУМ метрикам сразу: совпадение масок и качество вердикта.

Зачем: 8 сентября 2026 выяснилось, что метрики расходятся — веса с IoU 0.5101 (+25 %)
дали сбалансированную точность гибрида 0.733 против 0.772 у прежних. Отбор только
по IoU ведёт не туда, отбор только по вердикту слеп к качеству масок.

Скрипт собирает обе метрики по всем прогонам и строит фронт Парето: кандидаты,
которых никто не превосходит одновременно по обеим осям.

    python tools/rank_candidates.py --results-root /mnt/project/.../results
    python tools/rank_candidates.py --results-root ... --hybrid-logs ~/dp/jobs
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read_iou(results_root: Path) -> dict[str, dict]:
    """Собирает IoU из всех каталогов eval_*/latest/metrics.json."""
    out: dict[str, dict] = {}
    for d in sorted(results_root.glob("eval_*")):
        mj = d / "latest" / "metrics.json"
        if not mj.exists():
            cand = sorted(d.glob("*/metrics.json"))
            if not cand:
                continue
            mj = cand[-1]
        try:
            data = json.loads(mj.read_text(encoding="utf-8"))
        except Exception:
            continue
        methods = data.get("methods") or []
        if not methods:
            continue
        entries = methods[0].get("entries") or []
        ious = [e["pixel_metrics"]["iou"] for e in entries
                if e.get("pixel_metrics") and e["pixel_metrics"].get("iou") is not None]
        if not ious:
            continue
        tag = d.name[len("eval_"):]
        # Разброс по фолдам важнее среднего: при 52 парах std между фолдами доходит до 0.13,
        # и кандидаты, различающиеся на 0.05, статистически неразличимы.
        agg = (methods[0].get("aggregates") or {}).get("iou_across_folds") or {}
        out[tag] = {
            "iou": sum(ious) / len(ious),
            "n": len(ious),
            "zeros": sum(1 for v in ious if v == 0),
            "latency": _median([e.get("latency_ms") for e in entries if e.get("latency_ms")]),
            "fold_mean": agg.get("mean"),
            "fold_std": agg.get("std"),
        }
    return out


def _median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else (vals[m - 1] + vals[m]) / 2


def read_hybrid(logs_dir: Path) -> dict[str, dict]:
    """Достаёт сбалансированную точность из логов hybrid_check_*.out."""
    out: dict[str, dict] = {}
    for f in sorted(logs_dir.glob("hybrid_check_*.out")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        mw = re.search(r"YOLO:\s+\S*/([^/\s]+\.pt)", text)
        mb = re.search(r"full hybrid \(shipped\)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
        if not (mw and mb):
            continue
        out[mw.group(1)] = {
            "recall": float(mb.group(1)),
            "spec": float(mb.group(2)),
            "balanced": float(mb.group(3)),
            "log": f.name,
        }
    return out


def pareto(rows: list[dict], keys: tuple[str, str], eps: float = 0.01) -> list[dict]:
    """Кандидаты, которых никто не превосходит по обеим осям ЗАМЕТНО.

    Допуск обязателен. Без него p4_mix_s0 выбывал из фронта из-за проигрыша
    в 0.001 сбалансированной точности — при том, что два прогона одной и той же
    конфигурации, отличающиеся только сидом, расходятся на 0.05-0.08 по IoU.
    Доминирование в пределах шума измерения — не доминирование, а иллюзия точности.

    Значение по умолчанию 0.01 выбрано с запасом в меньшую сторону: оно на порядок
    меньше наблюдаемого разброса между сидами, поэтому отбрасывает только явные
    совпадения, а не реальные различия.
    """
    front = []
    for a in rows:
        dominated = any(
            b is not a
            and b[keys[0]] >= a[keys[0]] - eps and b[keys[1]] >= a[keys[1]] - eps
            and (b[keys[0]] > a[keys[0]] + eps or b[keys[1]] > a[keys[1]] + eps)
            for b in rows
        )
        if not dominated:
            front.append(a)
    return front



def print_markdown(rows: list[dict], front: set[int]) -> None:
    """Итоговая таблица в markdown — для главы о результатах."""
    print()
    print("| кандидат | IoU | сбаланс. точность | мс/пара | фронт Парето |")
    print("|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: -x["iou"]):
        print("| `%s` | %.4f | %.3f | %s | %s |" % (
            r["name"], r["iou"], r["balanced"],
            "%.0f" % r["latency"] if r["latency"] else "—",
            "**да**" if id(r) in front else ""))
    print()
    print("Фронт Парето — кандидаты, которых никто не превосходит по обеим осям сразу.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--hybrid-logs", type=Path, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0.01,
                    help="допуск фронта Парето: разница меньше него считается шумом")
    ap.add_argument("--markdown", action="store_true",
                    help="итоговая таблица в markdown — вставляется в работу как есть")
    ap.add_argument("--only", default=None,
                    help="подстрока в имени прогона, например v55 — чтобы не смешивать "
                         "измерения, сделанные разными версиями кода")
    args = ap.parse_args()

    ious = read_iou(args.results_root)
    # Числа, полученные разными версиями кода, в одной таблице смешивать нельзя:
    # до 17.09.2026 оценка шла по 52 парам из 55 и с масками в пониженном разрешении.
    if args.only:
        ious = {k: v for k, v in ious.items() if args.only in k}
    hyb = read_hybrid(args.hybrid_logs) if args.hybrid_logs else {}

    print("=== МЕТРИКА 1: совпадение масок (eval_cv) ===")
    print("%-26s %8s %16s %6s %7s %8s" % (
        "прогон", "IoU", "по фолдам ±std", "нулей", "n", "мс/пара"))
    print("-" * 76)
    for tag, v in sorted(ious.items(), key=lambda kv: -kv[1]["iou"])[: args.top]:
        fold = ("%.4f ±%.4f" % (v["fold_mean"], v["fold_std"])
                if v.get("fold_mean") is not None else "—")
        print("%-26s %8.4f %16s %6d %7d %8s" % (
            tag[:25], v["iou"], fold, v["zeros"], v["n"],
            "%.0f" % v["latency"] if v["latency"] else "—"))
    print()
    print("std по фолдам показывает, различимы ли кандидаты: разница меньше std — шум.")

    if hyb:
        print()
        print("=== МЕТРИКА 2: качество вердикта (гибрид) ===")
        print("%-30s %8s %8s %10s" % ("веса", "полнота", "специф.", "сбаланс."))
        print("-" * 60)
        for w, v in sorted(hyb.items(), key=lambda kv: -kv[1]["balanced"]):
            print("%-30s %8.3f %8.3f %10.3f" % (w[:29], v["recall"], v["spec"], v["balanced"]))

    # Сопоставление имён: теги оценок обрастают префиксами прогонов (fx_, control_, p1_),
    # а веса называются <имя>_best.pt. Сводим по общему ядру имени.
    def core(name: str) -> str:
        n = name.replace(".pt", "")
        for pref in ("fx_", "fixed_", "eval_"):
            if n.startswith(pref):
                n = n[len(pref):]
        # _v55 — метка пересчёта на исправленном коде (55 пар вместо 52); к весам
        #        она не относится, поэтому при сведении имён снимается.
        for suf in ("_best", "_fixed", "_pinned", "_v55"):
            if n.endswith(suf):
                n = n[: -len(suf)]
        return n

    hyb_by_core = {core(w): (w, v) for w, v in hyb.items()}
    rows = []
    seen: set[str] = set()
    for tag, v in sorted(ious.items(), key=lambda kv: -kv[1]["iou"]):
        c = core(tag)
        hit = hyb_by_core.get(c)
        if hit is None:
            continue
        if c in seen:      # одни и те же веса оценены несколько раз — берём лучший прогон
            continue
        seen.add(c)
        rows.append({"name": tag, "weights": hit[0], "iou": v["iou"],
                     "balanced": hit[1]["balanced"], "zeros": v["zeros"], "latency": v["latency"]})

    if rows:
        print()
        print("=== ОБЕ МЕТРИКИ СРАЗУ ===")
        print("%-28s %8s %10s %8s  %s" % ("кандидат", "IoU", "сбаланс.", "мс/пара", "фронт Парето"))
        print("-" * 72)
        front = {id(r) for r in pareto(rows, ("iou", "balanced"), args.epsilon)}
        for r in sorted(rows, key=lambda x: -(x["iou"] + x["balanced"])):
            print("%-28s %8.4f %10.3f %8s  %s" % (
                r["name"][:27], r["iou"], r["balanced"],
                "%.0f" % r["latency"] if r["latency"] else "—",
                "ДА" if id(r) in front else ""))
        print()
        print("Фронт Парето — кандидаты, которых никто не превосходит по обеим осям сразу.")
        print("Допуск %.3f: разница меньше него — шум, а не превосходство." % args.epsilon)
        print("Выбор внутри фронта — решение о том, что важнее: маски или вердикт.")
        if args.markdown:
            print_markdown(rows, front)
    else:
        print()
        print("Пар «IoU + вердикт» пока нет: гибрид посчитан не для тех весов, что оценены eval_cv.")


if __name__ == "__main__":
    main()
