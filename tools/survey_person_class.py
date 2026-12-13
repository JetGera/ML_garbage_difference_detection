"""Koľko je v našich scénach ľudí — kontrola realizovateľnosti viactriedneho modelu (P5).

Zámer P5: naučiť detektor triedy `trash / person / vegetation` namiesto jednej,
aby mala sieť «kam položiť» pixel, ktorý teraz musí priraďovať
k odpadu. Skôr než sa na to minú GPU-hodiny, treba odpovedať na otázku, na ktorú
sa nedá odpovedať úvahou: **sú v datasete ľudia, a koľko**.

Triedu `vegetation` zámerne neoznačujeme: v COCO nie je, a jesenných scén s lístím
v datasete niet vôbec. Trieda `person` v COCO je, preto značenie pre ňu možno
získať štandardným detektorom — tu najprv počítame, koľko sa ho nazbiera.

Kritérium zadané vopred (aby sa neprispôsobovalo výsledku):
    < 10 scén s ľuďmi         -> triedu netrénujeme, P5 sa uzatvára ako nemerateľné
    10-20 scén                -> trénujeme, ale výsledok bude v rámci šumu
    > 20 scén                 -> plnohodnotný experiment je oprávnený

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
                    help="štandardné COCO váhy (nie naše doladené — tým je trieda person neznáma)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="vyššie než zvyčajne: zaujímajú nás istí ľudia, nie siluety v šume")
    ap.add_argument("--device", default="0")
    ap.add_argument("--save-labels", type=Path, default=None,
                    help="kam uložiť YOLO značenie ľudí (ak sa rozhodneme trénovať)")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs
    from ultralytics import YOLO

    pairs, skipped = discover_pairs(args.pairs_root)
    print("scén: %d (preskočených adresárov: %d)" % (len(pairs), len(skipped)))
    print("model: %s, prah istoty %.2f" % (args.model, args.conf))
    print()

    model = YOLO(args.model)
    if args.save_labels:
        args.save_labels.mkdir(parents=True, exist_ok=True)

    scenes_with_person = 0
    total_person = 0
    per_scene: list[tuple[str, int, int, float]] = []

    for pair in pairs:
        # Pozeráme obe snímky: človek sa môže dostať iba do jednej z nich,
        # a na značenie sa hodia obe snímky.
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

    print("%-14s %8s %8s %12s" % ("scéna", "na 'pred'", "na 'po'", "max. podiel snímky"))
    print("-" * 48)
    for pid, nb, na, area in sorted(per_scene, key=lambda r: -r[3]):
        print("%-14s %8d %8d %11.3f %%" % (pid[:13], nb, na, area * 100))

    print()
    print("scén s ľuďmi: %d z %d (%.0f %%)" % (
        scenes_with_person, len(pairs), 100.0 * scenes_with_person / max(len(pairs), 1)))
    print("inštancií spolu: %d" % total_person)
    print()
    if scenes_with_person < 10:
        print("ZÁVER: triedu `person` nie je na čom trénovať (< 10 scén). P5 v časti ľudí")
        print("       sa uzatvára ako nemerateľné — je to výsledok, nie vynechaná práca.")
    elif scenes_with_person <= 20:
        print("ZÁVER: dát je málo (10-20 scén). Rozdiel bude v rámci rozptylu medzi")
        print("       behmi (u nás je 0.05-0.24 v IoU) — trénovať sa dá, ale")
        print("       tvrdiť zlepšenie pri takom počte scén sa nedá.")
    else:
        print("ZÁVER: dát je dosť (> 20 scén), viactriedny experiment je oprávnený.")


if __name__ == "__main__":
    main()
