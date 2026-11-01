"""Сравнение наборов весов фьюжна по сбалансированной точности, а не только по AUC.

Зачем: `eval_hybrid search` подбирает веса по AUC на 62 сложных негативах, но решение
системы принимается порогом, и итоговая метрика работы — сбалансированная точность.
Эти две вещи не обязаны совпадать: конфигурация с лучшим AUC может дать худший вердикт
при том же пороге.

    python tools/compare_fusion_weights.py --cache results/eval_hybrid/signals.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from launcher.hybrid_fusion import FUSION_CONFIG, fuse  # noqa: E402

# Типы негативов, по которым считается специфичность (как в tools/ablation.py).
NEG_KINDS = ("still_garbage", "paintover", "partial", "already_clean",
             "not_cleaned_real", "framed_out", "not_same_scene")

CANDIDATES = [
    ("текущая (0.3 / 0.5 / 0.2)", {"w_yolo_area": 0.3, "w_dirty": 0.5, "w_clip": 0.2}),
    ("подбор под p2_c6_s1 (0.4 / 0.0 / 0.6)", {"w_yolo_area": 0.4, "w_dirty": 0.0, "w_clip": 0.6}),
    ("подбор под прежние (0.3 / 0.1 / 0.6)", {"w_yolo_area": 0.3, "w_dirty": 0.1, "w_clip": 0.6}),
    ("компромисс (0.4 / 0.2 / 0.4)", {"w_yolo_area": 0.4, "w_dirty": 0.2, "w_clip": 0.4}),
    ("только площадь (1.0 / 0.0 / 0.0)", {"w_yolo_area": 1.0, "w_dirty": 0.0, "w_clip": 0.0}),
    ("без текста (0.5 / 0.5 / 0.0)", {"w_yolo_area": 0.5, "w_dirty": 0.5, "w_clip": 0.0}),
]


def score(pos, neg, weights) -> tuple[float, float, float]:
    cfg = dict(FUSION_CONFIG)
    cfg.update(weights)
    hit = [fuse(r["signals"], cfg).verdict == "cleaned" for r in pos]
    miss = [fuse(r["signals"], cfg).verdict == "cleaned" for r in neg]
    recall = sum(hit) / len(pos)
    spec = 1 - sum(miss) / len(neg)
    return recall, spec, (recall + spec) / 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()

    data = [r for r in json.loads(args.cache.read_text(encoding="utf-8"))
            if "signals" in r and "error" not in r]
    pos = [r for r in data if r.get("kind") == "cleaned"]
    neg = [r for r in data if r.get("kind") in NEG_KINDS]
    print("уборок: %d, негативов: %d" % (len(pos), len(neg)))
    print()
    print("%-40s %9s %9s %11s" % ("веса площадь/загрязн./текст", "полнота", "специф.", "сбаланс."))
    print("-" * 72)
    rows = []
    for label, w in CANDIDATES:
        r, s, b = score(pos, neg, w)
        rows.append((b, label, r, s))
        print("%-40s %9.3f %9.3f %11.3f" % (label, r, s, b))
    print("-" * 72)
    best = max(rows)
    print("лучшая по сбалансированной точности: %s -> %.3f" % (best[1], best[0]))
    cur = next(x for x in rows if x[1].startswith("текущая"))
    print("текущая: %.3f | разница: %+.3f" % (cur[0], best[0] - cur[0]))
    print()
    print("Если у победителя вес загрязнённости равен нулю — EfficientNet можно убрать")
    print("из боевого пайплайна целиком, это экономит ~2.4 с на пару.")


if __name__ == "__main__":
    main()
