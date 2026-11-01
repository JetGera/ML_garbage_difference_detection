"""Obrázok výsledku pre používateľa: čo zmizlo a čo zostalo, na fotografii pred upratovaním.

Pôvodný náhľad bola mriežka štyroch panelov s anglickými popismi, kde mala každá
detekcia inú farbu — používateľ z nej nevyčítal, čo sa vlastne započítalo. Tu je jedna
fotografia „pred“ a dve farby:

  * zelená   — odpad z fotografie „pred“, ktorý na fotografii „po“ už nie je,
  * červená  — odpad, ktorý detektor našiel aj na fotografii „po“ (premietnutý cez
               homografiu do súradníc fotografie „pred“).

Ak sa dvojica nedá zarovnať, nie je čo porovnať po pixeloch: zobrazí sa iba odpad
z fotografie „pred“ jednou neutrálnou farbou.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REMOVED_BGR = (70, 175, 40)     # zelená
REMAINING_BGR = (40, 40, 220)   # červená
UNKNOWN_BGR = (0, 170, 240)     # oranžová — bez zarovnania
FILL_ALPHA = 0.45


def _binary_mask(path: str | Path | None, shape: tuple[int, int]) -> np.ndarray | None:
    if path is None:
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.ndim == 3:  # ultralytics patchuje cv2.imread na 3 kanály
        mask = mask[..., 0]
    h, w = shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _paint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> None:
    if not mask.any():
        return
    overlay = image.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, FILL_ALPHA, image, 1 - FILL_ALPHA, 0, dst=image)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2, lineType=cv2.LINE_AA)


def _after_to_preview(matcher, before_path, after_path, after_mask_full: np.ndarray,
                      preview_shape: tuple[int, int]) -> np.ndarray | None:
    """Masky z fotografie „po“ premietnuté do súradníc náhľadu fotografie „pred“."""
    aligned = matcher.align_pair(before_path, after_path) if matcher is not None else None
    if not aligned or aligned.get("homography") is None:
        return None
    mult = 8 if getattr(matcher, "_backend", None) == "loftr" else 1
    after_work = matcher._load_gray(after_path, multiple_of=mult)
    if after_work is None:
        return None
    bh_w, bw_w = aligned["before_gray"].shape[:2]
    ah_w, aw_w = after_work.shape[:2]
    ah_f, aw_f = after_mask_full.shape[:2]
    ph, pw = preview_shape
    to_after_work = np.diag([aw_w / aw_f, ah_w / ah_f, 1.0])
    to_preview = np.diag([pw / bw_w, ph / bh_w, 1.0])
    homography = to_preview @ np.asarray(aligned["homography"], dtype=np.float64) @ to_after_work
    warped = cv2.warpPerspective(after_mask_full.astype(np.uint8) * 255, homography, (pw, ph),
                                 flags=cv2.INTER_NEAREST)
    return warped > 0


def build_result_preview(before_path, after_path, before_masks_path, after_masks_path,
                         matcher, out_path: str | Path, max_side: int = 1280) -> Path | None:
    image = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = min(max_side / max(h, w, 1), 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ph, pw = image.shape[:2]

    before = _binary_mask(before_masks_path, (ph, pw))
    if before is None:
        return None

    after_full = None
    if after_masks_path is not None:
        raw = cv2.imread(str(after_masks_path), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            after_full = (raw[..., 0] if raw.ndim == 3 else raw) > 0

    remaining = None
    if after_full is not None:
        remaining = _after_to_preview(matcher, before_path, after_path, after_full, (ph, pw))

    if remaining is None:
        _paint(image, before, UNKNOWN_BGR)
    else:
        # Malá tolerancia na nepresnosť zarovnania: odpad, ktorý sa s nálezom na „po“
        # prekrýva po rozšírení o niekoľko pixelov, sa nepočíta ako odstránený.
        grown = cv2.dilate(remaining.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        _paint(image, before & ~grown, REMOVED_BGR)
        _paint(image, remaining, REMAINING_BGR)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image)
    return out
