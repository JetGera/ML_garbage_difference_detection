"""Porovnanie dvoch spôsobov rozmazania evidenčných čísel (launcher/anonymize.py).

    crude  — spodná časť rámčeka každého vozidla z modelu COCO (bez ďalšieho modelu),
    model  — rámčeky detektora evidenčných čísel (+ okraj),
    both   — zjednotenie.

Dáta: snímky Open Images V7 (validačná časť) s anotovanou triedou „Vehicle registration plate“
(/m/01jfm_), CSV v tvare validation-annotations-bbox.csv.

Metriky (na číslo / na snímku):
    recall@0.9   podiel čísel, ktorých plocha je rozmazaná aspoň z 90 %,
    recall@0.5   to isté pri 50 % (číslo je aspoň čiastočne nečitateľné),
    plocha       priemerný podiel snímky rozmazaný kvôli číslam (bez ľudí) — strata obsahu,
    čas          medián času na snímku vrátane detekcie.

Použitie:
    python -m tools.eval_plate_blur --images datasets/external/openimages_plates/images \
        --boxes datasets/external/openimages_plates/plates_200.csv --out results/plate_blur
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from launcher.anonymize import PLATE_PAD, Anonymizer, _box_mask, crude_plate_boxes

PLATE_LABEL = "/m/01jfm_"


def load_boxes(path: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    boxes: dict[str, list] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["LabelName"] == PLATE_LABEL:
                boxes[row["ImageID"]].append(
                    (float(row["XMin"]), float(row["YMin"]), float(row["XMax"]), float(row["YMax"]))
                )
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--boxes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--previews", type=int, default=12)
    args = parser.parse_args()

    images_dir, out = Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt = load_boxes(Path(args.boxes))
    anonymizer = Anonymizer()
    if not anonymizer.plate_model_available:
        raise SystemExit("Chýbajú váhy detektora čísel (ANONYMIZE_PLATE_WEIGHTS).")

    methods = ("crude", "model", "both")
    coverage = {m: [] for m in methods}
    area = {m: [] for m in methods}
    times = {"coco": [], "plates": []}
    per_image = []
    for index, (image_id, plates) in enumerate(sorted(gt.items())):
        path = images_dir / f"{image_id}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            continue
        h, w = image.shape[:2]

        # Čas oboch modelov zvlášť: crude potrebuje len COCO, model aj detektor čísel.
        anonymizer._ensure()
        started = time.perf_counter()
        found = anonymizer.detect(image)
        detect_time = time.perf_counter() - started
        started = time.perf_counter()
        anonymizer._plate_model.predict(image, imgsz=1280, conf=0.25, device=anonymizer.device, verbose=False)
        plate_time = time.perf_counter() - started
        times["coco"].append(detect_time - plate_time)
        times["plates"].append(plate_time)

        regions = {
            "crude": _box_mask((h, w), crude_plate_boxes(found["vehicle_boxes"])),
            "model": _box_mask((h, w), found["plate_boxes"], pad=PLATE_PAD),
        }
        regions["both"] = regions["crude"] | regions["model"]

        row = {"image": image_id, "plates": len(plates), "vehicles": len(found["vehicle_boxes"]), "detected": len(found["plate_boxes"])}
        for method in methods:
            region = regions[method]
            area[method].append(float(region.mean()))
            covs = []
            for x1, y1, x2, y2 in plates:
                xa, ya, xb, yb = int(x1 * w), int(y1 * h), max(int(x1 * w) + 1, int(np.ceil(x2 * w))), max(int(y1 * h) + 1, int(np.ceil(y2 * h)))
                covs.append(float(region[ya:yb, xa:xb].mean()))
            coverage[method].extend(covs)
            row[method] = [round(c, 2) for c in covs]
        per_image.append(row)

        if index < args.previews:
            panels = []
            for method in methods:
                panel = image.copy()
                panel[regions[method]] = (panel[regions[method]] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
                for x1, y1, x2, y2 in plates:
                    cv2.rectangle(panel, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 0), 2)
                cv2.putText(panel, method, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                panels.append(panel)
            cv2.imwrite(str(out / f"{image_id}.jpg"), cv2.resize(np.hstack(panels), None, fx=0.5, fy=0.5))

    def recall(values, threshold):
        return round(float(np.mean([v >= threshold for v in values])), 3) if values else None

    summary = {
        "images": len(per_image),
        "plates": len(coverage["crude"]),
        "medianSecondsCoco": round(float(np.median(times["coco"][1:])), 3),
        "medianSecondsPlateModel": round(float(np.median(times["plates"][1:])), 3),
        "methods": {
            m: {
                "recall@0.9": recall(coverage[m], 0.9),
                "recall@0.5": recall(coverage[m], 0.5),
                "meanBlurredFraction": round(float(np.mean(area[m])), 4),
            }
            for m in methods
        },
    }
    (out / "summary.json").write_text(json.dumps({**summary, "perImage": per_image}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
