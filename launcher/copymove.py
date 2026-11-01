"""Copy-move signal: is part of the `after` photo a copy of another part of it?

The realistic paint-over (tools/build_tamper_attacks.py, level `patch`) cuts clean
ground from the same frame and pastes it over the litter. Real texture and real sensor
noise, so the flat-fill veto misses it. What it leaves is two nearly identical regions
of one image at a fixed offset — classic copy-move detection.

SIFT keypoints of the image are matched against themselves, matches shorter than
`min_shift` are dropped (ordinary self-similarity of texture), the rest are grouped by
the quantised shift vector. The size of the largest group is the signal.

The global variant also fires on internet photos with repeated content (collages,
watermarks) and on repetitive ground (paving), so the hybrid counts only matches with
at least one end inside the area where the litter was — the pasted patch has to land
there. Measured in AI/experiments.md (2026-10-26); on since 26.10.2026 (threshold 8).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def copymove_group(image_path: str | Path, region: np.ndarray | None = None, *,
                   max_side: int = 1600, min_shift: int = 80, ratio: float = 0.7,
                   bin_px: int = 16) -> int:
    """Largest group of self-matches sharing one shift vector.

    `region` (bool mask in any resolution of the same frame) keeps only matches with
    at least one end inside it; None counts the whole image.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0
    if image.ndim == 3:  # ultralytics patches cv2.imread to always return 3 dims
        image = image[..., 0]
    scale = max_side / max(image.shape[:2])
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]

    inside = None
    if region is not None:
        inside = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if not inside.any():
            return 0

    sift = cv2.SIFT_create(nfeatures=4000)
    kp, desc = sift.detectAndCompute(image, None)
    if desc is None or len(kp) < 20:
        return 0

    # k=3: the first neighbour of every point is the point itself; Lowe's test then
    # compares the second candidate with the third.
    knn = cv2.BFMatcher().knnMatch(desc, desc, k=3)
    offsets: Counter = Counter()
    for group in knn:
        if len(group) < 3:
            continue
        first, second = group[1], group[2]
        if first.distance > ratio * second.distance:
            continue
        p1 = np.array(kp[first.queryIdx].pt)
        p2 = np.array(kp[first.trainIdx].pt)
        shift = p2 - p1
        if np.linalg.norm(shift) < min_shift:
            continue
        if inside is not None:
            hit = False
            for x, y in (p1, p2):
                xi, yi = min(int(x), w - 1), min(int(y), h - 1)
                hit = hit or bool(inside[yi, xi])
            if not hit:
                continue
        offsets[(int(shift[0] // bin_px), int(shift[1] // bin_px))] += 1
    return offsets.most_common(1)[0][1] if offsets else 0


def litter_region_in_after(matcher, before_path, after_path, before_mask_path,
                           grow_px: int = 15) -> np.ndarray | None:
    """`before` litter mask projected into `after` working coordinates (bool), or None.

    The alignment homography maps `after` onto `before`; its inverse brings the
    litter area to where a pasted patch would have to sit in `after`.
    """
    mask = cv2.imread(str(before_mask_path), cv2.IMREAD_GRAYSCALE) if before_mask_path else None
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[..., 0]
    aligned = matcher.align_pair(before_path, after_path)
    if not aligned or aligned.get("homography") is None:
        return None
    mult = 8 if getattr(matcher, "_backend", None) == "loftr" else 1
    after_work = matcher._load_gray(after_path, multiple_of=mult)
    if after_work is None:
        return None
    bh, bw = aligned["before_gray"].shape[:2]
    ah, aw = after_work.shape[:2]
    litter = cv2.resize((mask > 0).astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST)
    try:
        inverse = np.linalg.inv(np.asarray(aligned["homography"], dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    warped = cv2.warpPerspective(litter * 255, inverse, (aw, ah), flags=cv2.INTER_NEAREST) > 0
    if grow_px > 0:
        k = 2 * grow_px + 1
        warped = cv2.dilate(warped.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return warped
