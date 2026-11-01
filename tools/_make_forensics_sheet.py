"""Obrázok do práce: generatívne „po“ vedľa mapy TruFor (P20).

Riadok = jeden pár: „pred“ | „po“ (vyrobené generatívnym modelom) | mapa manipulácie
TruFor so skóre. Ukazuje to isté, čo tabuľka v `experiments.md` (24.09.2026): detektor
vidí rozmazanú výplň v scéne 65, presvedčivé úpravy nevidí.

    python tools/_make_forensics_sheet.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
DATASET = _PROJEKT.parent / "Dataset"
FORENSICS = _PROJEKT / "results" / "forensics"
TILE_H = 260


def local(path: str) -> Path:
    return DATASET / path.split("/dp/Dataset/", 1)[1]


def fit(image: np.ndarray) -> np.ndarray:
    scale = TILE_H / image.shape[0]
    return cv2.resize(image, (max(1, round(image.shape[1] * scale)), TILE_H), interpolation=cv2.INTER_AREA)


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    pairs = json.loads((FORENSICS / "pairs.json").read_text(encoding="utf-8"))
    trufor = json.loads((FORENSICS / "trufor.json").read_text(encoding="utf-8"))
    maps = np.load(FORENSICS / "trufor.maps.npz")
    rows = []
    for pair in (p for p in pairs if p["population"] == "generated"):
        record = trufor[pair["after"]]
        before = cv2.imread(str(local(pair["before"])))
        after = cv2.imread(str(local(pair["after"])))
        heat = cv2.applyColorMap(maps[record["map_key"]], cv2.COLORMAP_INFERNO)
        heat = cv2.resize(heat, (after.shape[1], after.shape[0]), interpolation=cv2.INTER_NEAREST)
        tiles = [label(fit(before), f"{pair['id']}: pred"),
                 label(fit(after), "po (generovane)"),
                 label(fit(heat), f"TruFor skore {record['score']:.2f}")]
        row = np.hstack([np.hstack([t, np.full((TILE_H, 6, 3), 255, np.uint8)]) for t in tiles])
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((TILE_H, width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    sheet = np.vstack([np.vstack([r, np.full((6, width, 3), 255, np.uint8)]) for r in rows])
    out = FORENSICS / "generated_trufor.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"uložené {out} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
