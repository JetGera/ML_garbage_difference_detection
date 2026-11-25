"""pLitterStreet (Zenodo 8288500, CC BY 4.0) → YOLO-seg, one class, masks from SAM.

pLitterStreet has only bounding boxes (COCO, 10 classes, ~13 000 street images from
vehicle cameras). Our detector is a segmentation model, so each box is turned into a
pseudo-mask by SAM 2 prompted with that box:

  * the SAM mask is clipped to its box (a box prompt may leak into the background);
  * if the clipped mask covers < 10 % of the box, or the box is smaller than 8 px on a
    side, the box rectangle itself is used (counted as `fallback_rect`) — dropping the
    object instead would leave visible litter labelled as background;
  * class `trash bin` is skipped: a bin is not litter and would teach the opposite.

A random subset (`--max-images`) keeps the external share comparable with BePLi; a
contact sheet `qc_sheet.jpg` shows random results for a visual check before training.

  python tools/convert_plitter.py --ann <annotations_all.json> --images <dir with jpgs> \
      --out datasets/external/plitter_yolo --max-images 3500 --sam sam2.1_b.pt
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SKIP_CLASSES = {"trash bin"}


def mask_to_polygons(mask: np.ndarray, min_area: int = 6):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        eps = 0.002 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2))
    return out


def rect(x1, y1, x2, y2):
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-images", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sam", default="sam2.1_b.pt")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import SAM

    d = json.loads(args.ann.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    by_img = defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a)
    files = {p.name: p for p in args.images.rglob("*.jpg")}
    images = [im for im in d["images"] if im["file_name"] in files]
    print(f"images in json {len(d['images'])}, found on disk {len(images)}")
    random.Random(args.seed).shuffle(images)
    images = images[: args.max_images]

    img_dir, lab_dir = args.out / "images" / "train", args.out / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    sam = SAM(args.sam)
    stats, qc = Counter(), []
    for n, im in enumerate(images):
        path = files[im["file_name"]]
        img = cv2.imread(str(path))
        if img is None:
            stats["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        boxes = []
        for a in by_img.get(im["id"], []):
            if cats.get(a["category_id"]) in SKIP_CLASSES:
                stats["skipped_bin"] += 1
                continue
            x, y, bw, bh = a["bbox"]
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        polys = []
        masks = None
        big = [i for i, b in enumerate(boxes) if b[2] - b[0] >= 8 and b[3] - b[1] >= 8]
        if big:
            res = sam(img, bboxes=[list(boxes[i]) for i in big], device=args.device, verbose=False)[0]
            if res.masks is not None and len(res.masks.data) == len(big):
                masks = dict(zip(big, res.masks.data.cpu().numpy() > 0.5))
            else:
                stats["sam_count_mismatch"] += 1
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            sm = masks.get(i) if masks else None
            if sm is not None and sm.shape == (h, w):
                m = np.zeros((h, w), bool)
                m[y1:y2, x1:x2] = sm[y1:y2, x1:x2]
                if m.sum() >= 0.10 * (x2 - x1) * (y2 - y1):
                    ps = mask_to_polygons(m)
                    if ps:
                        polys.extend(ps)
                        stats["sam"] += 1
                        continue
            polys.append(rect(x1, y1, x2, y2))
            stats["fallback_rect"] += 1
        name = f"plitter_{path.stem}"
        cv2.imwrite(str(img_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = ["0 " + " ".join(f"{px / w:.6f} {py / h:.6f}" for px, py in p) for p in polys]
        (lab_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["images"] += 1
        stats["background" if not polys else "with_trash"] += 1
        if len(qc) < 24 and polys and random.Random(n).random() < 0.05:
            vis = img.copy()
            for p in polys:
                cv2.polylines(vis, [p.astype(np.int32)], True, (255, 0, 255), 2)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 1)
            qc.append(cv2.resize(vis, (640, int(640 * h / w))))
        if n % 250 == 0:
            print(n, dict(stats), flush=True)

    if qc:
        rows = [np.hstack([cv2.resize(q, (640, 360)) for q in qc[i:i + 4]])
                for i in range(0, len(qc) - len(qc) % 4, 4)]
        if rows:
            cv2.imwrite(str(args.out / "qc_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/train\nnames:\n  0: trash\n",
        encoding="utf-8")
    (args.out / "stats.json").write_text(json.dumps(dict(stats), indent=1), encoding="utf-8")
    print("done", dict(stats))


if __name__ == "__main__":
    main()
