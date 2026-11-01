"""Сравнение кэшей сигналов гибрида: прежняя модель детектора против новой.

Зачем: гибрид опирается не на IoU маски, а на УБЫЛЬ ПЛОЩАДИ между «до» и «после»
(вес 0.3 в фьюжне). Улучшение IoU детектора не гарантирует улучшения убыли площади:
если модель находит больше мусора и на «до», и на «после», разница не меняется.
Этот скрипт показывает, что именно изменилось в сигналах, а не только в итоговой метрике.

    python tools/compare_signals.py baseline.json new.json
    python tools/compare_signals.py baseline.json new.json --signal yolo_area_removal
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# Сигналы, которые реально входят в решение (см. launcher/hybrid_fusion.py).
KEY_SIGNALS = (
    "yolo_area_removal",
    "dirty_delta",
    "clip_litter_delta",
    "before_conf",
    "before_inst",
    "before_area_ratio",
)


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for item in data:
        sig = item.get("signals") or {}
        out[str(item.get("id"))] = {
            "label": item.get("label"),
            "kind": item.get("kind"),
            "signals": sig,
        }
    return out


def num(value) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path, help="кэш сигналов прежней модели")
    ap.add_argument("new", type=Path, help="кэш сигналов новой модели")
    ap.add_argument("--signal", default=None, help="показать пары с наибольшим изменением этого сигнала")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    base, new = load(args.baseline), load(args.new)
    common = sorted(set(base) & set(new))
    print("записей: эталон %d, новая %d, общих %d" % (len(base), len(new), len(common)))
    if not common:
        raise SystemExit("нет общих записей — кэши от разных наборов")

    # Разделяем по метке: уборка (1) и не уборка (0). Сигналы должны расти на первых
    # и не расти на вторых — иначе улучшение детектора не помогает вердикту.
    groups = {1: [k for k in common if base[k]["label"] == 1],
              0: [k for k in common if base[k]["label"] == 0]}
    print("  из них уборок: %d, не-уборок: %d" % (len(groups[1]), len(groups[0])))

    print()
    print("%-22s %-11s %9s %9s %9s   %s" % ("сигнал", "группа", "эталон", "новая", "разница", "вырос/упал"))
    print("-" * 88)
    for sig in KEY_SIGNALS:
        for label in (1, 0):
            vals = [(num(base[k]["signals"].get(sig)), num(new[k]["signals"].get(sig)))
                    for k in groups[label]]
            vals = [(a, b) for a, b in vals if a is not None and b is not None]
            if not vals:
                continue
            mb = statistics.mean(a for a, _ in vals)
            mn = statistics.mean(b for _, b in vals)
            up = sum(1 for a, b in vals if b > a + 1e-6)
            down = sum(1 for a, b in vals if b < a - 1e-6)
            name = "уборка" if label == 1 else "не уборка"
            print("%-22s %-11s %9.4f %9.4f %+9.4f   %d / %d" % (sig, name, mb, mn, mn - mb, up, down))
        print()

    print("Как читать: у сигналов группы «уборка» рост это хорошо, у «не уборка» — плохо")
    print("(растёт риск принять обман за уборку). Решающий сигнал — yolo_area_removal,")
    print("его удаление стоило 0.103 сбалансированной точности в ablation от 2026-08-02.")

    if args.signal:
        sig = args.signal
        rows = []
        for k in common:
            a, b = num(base[k]["signals"].get(sig)), num(new[k]["signals"].get(sig))
            if a is None or b is None:
                continue
            rows.append((b - a, k, a, b, base[k]["label"], base[k]["kind"]))
        rows.sort(key=lambda r: -abs(r[0]))
        print()
        print("наибольшие изменения %s:" % sig)
        print("%-26s %6s %8s %8s %9s  %s" % ("пара", "метка", "эталон", "новая", "разница", "тип"))
        for d, k, a, b, lab, kind in rows[: args.top]:
            print("%-26s %6s %8.4f %8.4f %+9.4f  %s" % (k[:25], lab, a, b, d, kind))


if __name__ == "__main__":
    main()
