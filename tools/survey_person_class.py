"""Сколько в наших сценах людей — проверка выполнимости многоклассовой модели (P5).

Замысел P5: научить детектор классам `trash / person / vegetation` вместо одного,
чтобы у сети был «куда положить» пиксель, который сейчас она вынуждена относить
к мусору. Прежде чем тратить на это GPU-часы, надо ответить на вопрос, на который
нельзя ответить рассуждением: **а есть ли в датасете люди, и сколько**.

Класс `vegetation` заведомо не размечаем: в COCO его нет, а осенних сцен с листвой
в датасете нет вообще. Класс `person` в COCO есть, поэтому разметку для него можно
получить стоковым детектором — здесь мы сначала считаем, сколько её наберётся.

Критерий, заданный заранее (чтобы не подгонять его под результат):
  < 10 сцен с людьми        -> класс не обучаем, P5 закрывается как неизмеримый
  10-20 сцен                -> обучаем, но результат будет в пределах шума
  > 20 сцен                 -> полноценный эксперимент оправдан

    python tools/survey_person_class.py --pairs-root <Dataset/!masks_for_training>
    python tools/survey_person_class.py --pairs-root ... --save-labels datasets/person_labels
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "metrics"))

COCO_PERSON = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-root", type=Path, required=True)
    ap.add_argument("--model", default="yolo26m-seg.pt",
                    help="стоковые COCO-веса (не наши дообученные — им класс person неизвестен)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="выше обычного: нас интересуют уверенные люди, а не силуэты в шуме")
    ap.add_argument("--device", default="0")
    ap.add_argument("--save-labels", type=Path, default=None,
                    help="куда сложить YOLO-разметку людей (если решим обучать)")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs
    from ultralytics import YOLO

    pairs, skipped = discover_pairs(args.pairs_root)
    print("сцен: %d (пропущено каталогов: %d)" % (len(pairs), len(skipped)))
    print("модель: %s, порог уверенности %.2f" % (args.model, args.conf))
    print()

    model = YOLO(args.model)
    if args.save_labels:
        args.save_labels.mkdir(parents=True, exist_ok=True)

    scenes_with_person = 0
    total_person = 0
    per_scene: list[tuple[str, int, int, float]] = []

    for pair in pairs:
        # Смотрим оба снимка: человек может попасть только в один из них,
        # и для разметки годятся оба кадра.
        counts = {}
        max_area = 0.0
        for role in ("before_path", "after_path"):
            path = Path(pair[role])
            res = model.predict(str(path), conf=args.conf, device=args.device,
                                verbose=False, classes=[COCO_PERSON])[0]
            n = 0 if res.boxes is None else len(res.boxes)
            counts[role] = n
            if n and res.boxes is not None:
                h, w = res.orig_shape
                for b in res.boxes.xywh.tolist():
                    max_area = max(max_area, (b[2] * b[3]) / float(w * h))
            if n and args.save_labels is not None and res.masks is not None:
                lines = []
                for poly in res.masks.xyn:
                    coords = " ".join("%.6f" % v for v in poly.reshape(-1))
                    if coords:
                        lines.append("0 " + coords)
                if lines:
                    stem = "%s_%s" % (str(pair["pair_id"]).replace(" ", "_"),
                                      "before" if role == "before_path" else "after")
                    (args.save_labels / (stem + ".txt")).write_text(
                        "\n".join(lines), encoding="utf-8")

        n_total = counts["before_path"] + counts["after_path"]
        if n_total:
            scenes_with_person += 1
            total_person += n_total
            per_scene.append((str(pair["pair_id"]), counts["before_path"],
                              counts["after_path"], max_area))

    print("%-14s %8s %8s %12s" % ("сцена", "на 'до'", "на 'после'", "макс. доля кадра"))
    print("-" * 48)
    for pid, nb, na, area in sorted(per_scene, key=lambda r: -r[3]):
        print("%-14s %8d %8d %11.3f %%" % (pid[:13], nb, na, area * 100))

    print()
    print("сцен с людьми: %d из %d (%.0f %%)" % (
        scenes_with_person, len(pairs), 100.0 * scenes_with_person / max(len(pairs), 1)))
    print("экземпляров всего: %d" % total_person)
    print()
    if scenes_with_person < 10:
        print("ВЫВОД: класс `person` обучать не на чем (< 10 сцен). P5 в части людей")
        print("       закрывается как неизмеримый — это результат, а не пропуск работы.")
    elif scenes_with_person <= 20:
        print("ВЫВОД: данных мало (10-20 сцен). Разница будет в пределах разброса между")
        print("       прогонами (у нас он 0.05-0.24 по IoU) — обучать можно, но")
        print("       утверждать улучшение по такому числу сцен нельзя.")
    else:
        print("ВЫВОД: данных достаточно (> 20 сцен), многоклассовый эксперимент оправдан.")


if __name__ == "__main__":
    main()
