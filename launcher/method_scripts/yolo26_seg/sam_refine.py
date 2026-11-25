"""Voliteľné zjemnenie veľkých inštancií segmentátorom SAM (experiment P45/P48, predvolene vypnuté).

Ak je nastavené `YOLO26_SAM_UNION=<cesta k váham, napr. sam3.pt>`, každá inštancia s plochou aspoň
`YOLO26_SAM_UNION_MIN_FRAC` (predvolene 0.005) snímky sa zjednotí s maskou SAM z promptu jej boxu.
Rovnaké pravidlo ako variant `union0.005` v `tools/p45_rocks_heaps_cv.py`.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .types import _SimpleMasks, _SimpleResult

_MODEL = None


def _model(weights: str):
    global _MODEL
    if _MODEL is None:
        from ultralytics import SAM
        _MODEL = SAM(weights)
    return _MODEL


def maybe_union(result: _SimpleResult, image: np.ndarray, device: str | None = None) -> _SimpleResult:
    weights = os.environ.get("YOLO26_SAM_UNION", "").strip()
    data = result.masks.data
    if not weights or data is None or data.shape[0] == 0:
        return result
    frac = float(os.environ.get("YOLO26_SAM_UNION_MIN_FRAC", "0.005"))
    mh, mw = data.shape[1:]
    h, w = image.shape[:2]
    areas = data.reshape(len(data), -1).sum(1)
    big = [i for i in range(len(data)) if areas[i] >= frac * mh * mw]
    if not big:
        return result
    sx, sy = w / mw, h / mh
    boxes = []
    for i in big:
        ys, xs = np.nonzero(data[i])
        boxes.append([xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy])
    kw = {"device": device} if device else {}
    r = _model(weights).predict(image, bboxes=boxes, verbose=False, **kw)[0]
    if r.masks is None:
        return result
    new = data.copy()
    for i, m in zip(big, r.masks.data.cpu().numpy()):
        m = m.astype(bool)
        if m.shape != (mh, mw):
            m = cv2.resize(m.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST).astype(bool)
        new[i] = new[i] | m
    return _SimpleResult(result.boxes, _SimpleMasks(new))
