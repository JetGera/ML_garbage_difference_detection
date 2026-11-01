"""Auxiliary signals for the hybrid cleanup score.

These complement the YOLO26-seg core (object/area removal) with:
  * clip_litter_delta   — global "dirtiness" drop before→after (CLIP zero-shot)
  * aligned_diff_ratio  — unsupervised change ratio on the LoFTR-aligned pair (SSIM)

Both are removal-oriented (higher = more cleanup) and degrade gracefully.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LitterDelta:
    available: bool
    before_litter: float = 0.0
    after_litter: float = 0.0
    delta: float = 0.0  # before - after, clamped to [0,1]; higher = cleaned more


def clip_litter_delta(gate, before_path: str | Path, after_path: str | Path) -> LitterDelta:
    """P(littered) before vs after via CLIP; delta = before - after (>=0 = improvement)."""
    b = gate.litter_score(before_path)
    a = gate.litter_score(after_path)
    if b is None or a is None:
        return LitterDelta(available=False)
    return LitterDelta(
        available=True,
        before_litter=round(float(b), 4),
        after_litter=round(float(a), 4),
        delta=round(float(max(0.0, b - a)), 4),
    )


def litter_fov_coverage(matcher, before_path, after_path, before_mask_path) -> float | None:
    """Share of the `before` litter that the `after` photo actually shows.

    Fraud/UX vector the per-photo checks miss: frame the litter out of the
    "after" shot and the detector reports it as removed. Using the LoFTR
    homography we map the after frame into before coordinates and measure how
    much of the detected litter falls inside it. Returns None if alignment or
    the mask is unavailable (caller then skips the check).
    """
    mask = cv2.imread(str(before_mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.ndim == 3:  # ultralytics patches cv2.imread to always return 3 dims
        mask = mask[..., 0]
    litter = mask > 0
    if int(np.count_nonzero(litter)) == 0:
        return 1.0  # nothing detected → nothing to verify; evidence gate handles it

    aligned = matcher.align_pair(before_path, after_path)
    if aligned is None:
        return None
    overlap = aligned["overlap_mask"] > 0
    h, w = overlap.shape[:2]
    litter_small = cv2.resize(litter.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    total = int(np.count_nonzero(litter_small))
    if total == 0:
        return 1.0
    return round(float(np.count_nonzero(litter_small & overlap)) / total, 4)


@dataclass
class AlignedDiff:
    available: bool
    change_ratio: float = 0.0  # fraction of the overlap that changed (0..1)
    overlap_ratio: float = 0.0
    inliers: int = 0
    # Anti-tampering: fraction of the CHANGED region that is unnaturally flat
    # (near-uniform) in the after image. Real cleanup reveals textured ground
    # (~0); a solid paint-over / inpaint fill is flat (~1). High => suspicious.
    flat_fill_ratio: float = 0.0


def aligned_diff_ratio(
    matcher,
    before_path: str | Path,
    after_path: str | Path,
    ssim_change_threshold: float = 0.6,
    win_size: int = 7,
    flat_std_threshold: float = 6.0,
    flat_window: int = 25,
) -> AlignedDiff:
    """Unsupervised change ratio + paint-over indicator on the aligned pair.

    Warps `after` onto `before` (via SceneMatcher.align_pair), computes a local
    SSIM map in the overlap. `change_ratio` = fraction of overlap that changed
    (litter removed). `flat_fill_ratio` = of that changed region, the fraction
    that is near-uniform in the after image — a paint-over / inpaint fraud tell.
    """
    try:
        from skimage.metrics import structural_similarity as ssim
    except Exception as exc:
        logger.warning("aligned_diff_ratio: skimage unavailable: %s", exc)
        return AlignedDiff(available=False)

    aligned = matcher.align_pair(before_path, after_path)
    if aligned is None:
        return AlignedDiff(available=False)

    before = aligned["before_gray"].astype(np.float32) / 255.0
    after = aligned["after_warped"].astype(np.float32) / 255.0
    overlap = aligned["overlap_mask"] > 0
    overlap_px = int(np.count_nonzero(overlap))
    if overlap_px < 100:
        return AlignedDiff(available=True, change_ratio=0.0, overlap_ratio=0.0, inliers=aligned["inliers"])

    try:
        _, ssim_map = ssim(before, after, win_size=win_size, full=True, data_range=1.0)
    except Exception as exc:
        logger.warning("aligned_diff_ratio: SSIM failed: %s", exc)
        return AlignedDiff(available=False)

    changed = (ssim_map < ssim_change_threshold) & overlap
    changed_px = int(np.count_nonzero(changed))
    change_ratio = changed_px / float(overlap_px)

    # Local std of the after image (0-255) within the changed region.
    flat_fill = 0.0
    if changed_px >= 100:
        af = aligned["after_warped"].astype(np.float32)
        k = (int(flat_window), int(flat_window))
        mean = cv2.boxFilter(af, -1, k)
        sq = cv2.boxFilter(af * af, -1, k)
        std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
        flat = std < flat_std_threshold
        flat_fill = float(np.count_nonzero(flat & changed)) / float(changed_px)

    total_px = before.shape[0] * before.shape[1]
    return AlignedDiff(
        available=True,
        change_ratio=round(change_ratio, 4),
        overlap_ratio=round(overlap_px / float(max(total_px, 1)), 4),
        inliers=int(aligned["inliers"]),
        flat_fill_ratio=round(flat_fill, 4),
    )


def match_brightness(after_path: str | Path, before_path: str | Path, out_path: str | Path,
                     mode: str = "lab_mean") -> Path | None:
    """Copy of `after` with its lightness brought to that of `before` (detector input only).

    Scene 14: `before` overcast, `after` in full sun (mean L 97 vs 129). The detector
    then misses the litter that is still there and the pair passes as cleaned.
      lab_mean — mean and spread of the L channel (LAB) matched to `before`
      lab_hist — full histogram of the L channel matched to `before`
    Colour channels are left alone. Returns None if an image cannot be read.
    """
    after = cv2.imread(str(after_path), cv2.IMREAD_COLOR)
    before = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    if after is None or before is None:
        return None
    lab = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)
    la = lab[..., 0].astype(np.float32)
    lb = cv2.cvtColor(before, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    if mode == "lab_mean":
        la = (la - la.mean()) / max(float(la.std()), 1e-3) * float(lb.std()) + float(lb.mean())
    elif mode == "lab_hist":
        src_hist = np.bincount(lab[..., 0].ravel(), minlength=256).astype(np.float64)
        ref_hist = np.bincount(lb.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
        src_cdf = np.cumsum(src_hist) / src_hist.sum()
        ref_cdf = np.cumsum(ref_hist) / ref_hist.sum()
        lut = np.interp(src_cdf, ref_cdf, np.arange(256))
        la = lut[lab[..., 0]]
    else:
        raise ValueError(f"unknown brightness mode: {mode}")
    lab[..., 0] = np.clip(la, 0, 255).astype(np.uint8)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out
