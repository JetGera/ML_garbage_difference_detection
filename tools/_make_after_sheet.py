import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Coding\DP\AI\Dataset\!masks_for_training")
OUT = Path(r"C:\Coding\DP\AI\projekt\results\eval_yolo26")
OUT.mkdir(parents=True, exist_ok=True)

CELL = 320
entries = []
for folder in sorted(ROOT.iterdir(), key=lambda p: p.name):
    if not folder.is_dir():
        continue
    for f in sorted(folder.iterdir()):
        if f.is_file() and "after" in f.stem.lower() and f.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            entries.append((folder.name, f))

print(f"{len(entries)} after images")
cols = 6
rows = math.ceil(len(entries) / cols)
half = math.ceil(len(entries) / 2)

for sheet_idx, chunk in enumerate([entries[:half], entries[half:]]):
    rows = math.ceil(len(chunk) / cols)
    sheet = np.zeros((rows * CELL, cols * CELL, 3), np.uint8)
    for i, (name, f) in enumerate(chunk):
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = CELL / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
        r, c = divmod(i, cols)
        sheet[r * CELL : r * CELL + img.shape[0], c * CELL : c * CELL + img.shape[1]] = img
        cv2.putText(sheet, f"{name}/{f.stem}"[:28], (c * CELL + 4, r * CELL + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"after_sheet_{sheet_idx}.jpg"), sheet)
    print(f"wrote after_sheet_{sheet_idx}.jpg ({len(chunk)} cells)")
