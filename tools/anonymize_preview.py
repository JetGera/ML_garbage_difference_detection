"""Prejde fotografie, rozmaže ľudí a čísla (launcher/anonymize.py) a uloží náhľady.

Použitie:
    python -m tools.anonymize_preview --root ../Dataset --out results/anonymize_preview [--plates crude]

Vypíše len snímky, na ktorých sa niečo našlo (ľudia, vozidlá), a čas na snímku.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from launcher.anonymize import Anonymizer

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--plates", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES and "mask" not in p.stem.lower())
    if args.limit:
        files = files[: args.limit]
    anonymizer = Anonymizer()
    rows, times = [], []
    for path in files:
        started = time.perf_counter()
        try:
            result = anonymizer.anonymize_file(path, plates=args.plates)
        except ValueError:
            continue
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        info = result.info()
        if info["persons"] or info["vehicles"]:
            rel = path.relative_to(root)
            name = "__".join(rel.parts)
            preview = cv2.resize(result.image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                buf.tofile(str(out / f"{Path(name).stem}.jpg"))
            rows.append({"file": str(rel), **info, "seconds": round(elapsed, 3)})
            print(f"{rel}: {info}  {elapsed:.2f}s")
    summary = {
        "images": len(times),
        "withPeopleOrVehicles": len(rows),
        "medianSeconds": round(float(np.median(times[1:] or times)), 3) if times else None,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
