"""Lightweight result containers for YOLO26-seg inference."""
from __future__ import annotations

import numpy as np


class _SimpleBoxes:
    __slots__ = ("xyxy", "conf", "cls")

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class _SimpleMasks:
    __slots__ = ("data",)

    def __init__(self, data: np.ndarray) -> None:
        self.data = data


class _SimpleResult:
    __slots__ = ("boxes", "masks")

    def __init__(self, boxes: _SimpleBoxes, masks: _SimpleMasks) -> None:
        self.boxes = boxes
        self.masks = masks
