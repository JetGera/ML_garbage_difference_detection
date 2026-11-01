"""Scene-consistency check for a before/after pair: is it the same location?

Even when each photo is a plausible outdoor cleanup scene (CLIP gate), we must
verify the two photos show the SAME place — otherwise a user could photograph
litter in place A and a clean spot in place B.

This is genuinely hard: cleanup removes a large fraction of the visual content
and viewpoints differ between the two shots. Empirically on the project dataset:

  * classical SIFT+RANSAC falsely rejected ~18% of genuine same-scene pairs
    (too few repeatable keypoints survive the appearance change);
  * global CLIP-embedding similarity could not separate locations (every photo
    is "an outdoor litter scene", so cross-location similarity is high).

  * LoFTR (detector-free deep matching) gave near-perfect separation:
    same-scene median ~2100 verified inliers vs cross-scene max ~9; a threshold
    of ~15 inliers keeps 98% of genuine pairs and rejects 100% of different
    locations, and it recovered every pair SIFT missed.

So LoFTR (via kornia) is the primary backend; SIFT is a fallback when kornia is
unavailable. The estimated homography also drives the app's semi-transparent
"align your after photo" overlay.

Graceful degradation: if neither backend is available, or an image has too
little texture, the check reports `uncertain` and defers to `on_uncertain`
instead of falsely rejecting an honest submission.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SceneMatchResult:
    same_scene: bool
    available: bool
    backend: str = "none"  # "loftr" | "sift" | "none"
    uncertain: bool = False
    reason: str | None = None
    keypoints_before: int = 0
    keypoints_after: int = 0
    good_matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    overlap_ratio: float = 0.0
    homography: list[list[float]] | None = field(default=None)
    # Porovnanie sa pokúsilo, ale skončilo chybou. Na rozdiel od `available=False`
    # (porovnávač je vypnutý alebo nie je nainštalovaný) to nie je „kontrola sa
    # nerobí“, ale „kontrola sa nepodarila“ a výsledok sa nesmie brať ako splnený.
    failed: bool = False


class SceneMatcher:
    def __init__(
        self,
        backend: str = "auto",  # "auto" | "loftr" | "sift"
        device: str = "auto",
        max_side: int = 640,
        ratio_test: float = 0.75,
        min_keypoints: int = 30,
        min_inliers: int = 15,
        min_inlier_ratio: float = 0.12,
        min_overlap: float = 0.10,
        ransac_reproj: float = 4.0,
        loftr_conf: float = 0.5,
        on_uncertain: str = "accept",
        second_opinion: bool = True,
        second_opinion_min_inliers: int = 30,
        second_opinion_min_ratio: float = 0.5,
    ) -> None:
        self.requested_backend = backend.strip().lower()
        self.requested_device = device
        self.max_side = int(max_side)
        self.ratio_test = float(ratio_test)
        self.min_keypoints = int(min_keypoints)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.min_overlap = float(min_overlap)
        self.ransac_reproj = float(ransac_reproj)
        self.loftr_conf = float(loftr_conf)
        self.on_uncertain = on_uncertain.strip().lower()
        self.second_opinion = bool(second_opinion)
        self.second_opinion_min_inliers = int(second_opinion_min_inliers)
        self.second_opinion_min_ratio = float(second_opinion_min_ratio)

        self._backend: str | None = None  # resolved: "loftr" | "sift" | None
        self._loftr = None
        self._sift = None
        self._torch = None
        self._device = "cpu"
        # A single analysis asks about the same pair up to three times (scene
        # match, aligned diff, field-of-view coverage), each of which used to
        # run its own LoFTR forward pass (~1 s wasted on a 12MP pair). Results
        # are deterministic for a given pair, so they are memoised here —
        # identical outputs, one pass.
        self._pair_cache: OrderedDict[tuple, object] = OrderedDict()
        self._pair_cache_limit = 8

    # ------------------------------------------------------------------
    # Backend resolution
    # ------------------------------------------------------------------

    def _resolve_device(self, torch) -> str:
        req = (self.requested_device or "auto").strip().lower()
        cuda = bool(torch.cuda.is_available())
        if req in {"cpu", "cpu:0"}:
            return "cpu"
        if req.startswith("cuda"):
            return req if cuda else "cpu"
        return "cuda" if cuda else "cpu"

    def _try_loftr(self) -> bool:
        try:
            import torch
            import kornia.feature as KF
        except Exception as exc:
            logger.info("LoFTR unavailable (kornia/torch import failed): %s", exc)
            return False
        try:
            self._torch = torch
            self._device = self._resolve_device(torch)
            self._loftr = KF.LoFTR(pretrained="outdoor").to(self._device).eval()
            return True
        except Exception as exc:
            logger.warning("LoFTR init failed: %s", exc)
            return False

    def _try_sift(self) -> bool:
        try:
            self._sift = cv2.SIFT_create(nfeatures=2000)
            return True
        except Exception as exc:
            logger.warning("SIFT unavailable: %s", exc)
            return False

    def _ensure_backend(self) -> str | None:
        if self._backend is not None:
            return self._backend or None
        chosen = ""
        if self.requested_backend in {"auto", "loftr"} and self._try_loftr():
            chosen = "loftr"
        elif self.requested_backend == "loftr":
            chosen = ""  # explicitly requested loftr but unavailable
        if not chosen and self.requested_backend in {"auto", "sift"} and self._try_sift():
            chosen = "sift"
        self._backend = chosen
        if chosen:
            logger.info("SceneMatcher backend: %s (device=%s)", chosen, self._device)
        else:
            logger.warning("SceneMatcher disabled: no backend available")
        return chosen or None

    @property
    def available(self) -> bool:
        return self._ensure_backend() is not None

    @property
    def status(self) -> dict[str, object]:
        return {"available": self.available, "backend": self._backend or "none", "device": self._device}

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _load_gray(self, path: str | Path, multiple_of: int = 1) -> np.ndarray | None:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        h, w = image.shape[:2]
        scale = min(self.max_side / max(h, w, 1), 1.0)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        if multiple_of > 1:
            nh -= nh % multiple_of
            nw -= nw % multiple_of
            nh, nw = max(multiple_of, nh), max(multiple_of, nw)
        return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)

    def _overlap_ratio(self, before_shape, after_shape, homography) -> float:
        bh, bw = before_shape[:2]
        ah, aw = after_shape[:2]
        after_corners = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]]).reshape(-1, 1, 2)
        try:
            warped = cv2.perspectiveTransform(after_corners, homography)
        except cv2.error:
            return 0.0
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, warped.astype(np.int32).reshape(-1, 2), 255)
        return float(np.count_nonzero(mask)) / float(max(bh * bw, 1))

    @staticmethod
    def _homography_sane(before_shape, after_shape, homography) -> bool:
        if homography is None or homography.shape != (3, 3) or not np.isfinite(homography).all():
            return False
        ah, aw = after_shape[:2]
        after_corners = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]]).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(after_corners, homography)
        area = abs(cv2.contourArea(warped.astype(np.float32)))
        before_area = float(before_shape[0] * before_shape[1])
        if area <= 1.0:
            return False
        return 0.2 <= area / max(before_area, 1.0) <= 5.0

    def _decide(self, before_shape, after_shape, pts_before, pts_after, good_count, backend) -> SceneMatchResult:
        """Shared decision from matched point sets (in before/after image coords).

        `good_count` is the number of putative matches (int), `pts_*` are the
        corresponding point arrays used for RANSAC.
        """
        if len(pts_before) < 8:
            return SceneMatchResult(
                same_scene=False,
                available=True,
                backend=backend,
                good_matches=int(good_count),
                inliers=len(pts_before),
                reason=(
                    "Fotografie pred a po nevyzerajú ako to isté miesto (takmer žiadne "
                    "zhodné body) – odfoťte 'po' z rovnakého uhla a miesta."
                ),
            )
        method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
        homography, inlier_mask = cv2.findHomography(
            pts_after, pts_before, method=method, ransacReprojThreshold=self.ransac_reproj,
            maxIters=10000, confidence=0.999,
        )
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        inlier_ratio = float(inliers / max(int(good_count), 1))
        sane = self._homography_sane(before_shape, after_shape, homography)
        overlap = self._overlap_ratio(before_shape, after_shape, homography) if sane else 0.0

        same = bool(sane and inliers >= self.min_inliers and inlier_ratio >= self.min_inlier_ratio and overlap >= self.min_overlap)
        reason = None if same else (
            "Fotografie pred a po nevyzerajú ako to isté miesto (málo zhodných bodov) – "
            "odfoťte 'po' z rovnakého uhla a miesta."
        )
        return SceneMatchResult(
            same_scene=same,
            available=True,
            backend=backend,
            good_matches=int(good_count),
            inliers=inliers,
            inlier_ratio=round(inlier_ratio, 4),
            overlap_ratio=round(overlap, 4),
            reason=reason,
            homography=homography.tolist() if (same and homography is not None) else None,
        )

    def _uncertain(self, backend: str, **kw) -> SceneMatchResult:
        same = self.on_uncertain != "reject"
        return SceneMatchResult(
            same_scene=same, available=True, backend=backend, uncertain=True,
            reason=None if same else "Nepodarilo sa overiť, či sú fotografie z toho istého miesta.",
            **kw,
        )

    # ------------------------------------------------------------------
    # Backends
    # ------------------------------------------------------------------

    def _match_loftr(self, before_path, after_path) -> SceneMatchResult:
        torch = self._torch
        before = self._load_gray(before_path, multiple_of=8)
        after = self._load_gray(after_path, multiple_of=8)
        if before is None or after is None:
            return SceneMatchResult(same_scene=True, available=False, backend="loftr")
        t0 = torch.from_numpy(before).float()[None, None].to(self._device) / 255.0
        t1 = torch.from_numpy(after).float()[None, None].to(self._device) / 255.0
        with torch.no_grad():
            corr = self._loftr({"image0": t0, "image1": t1})
        conf = corr["confidence"].cpu().numpy()
        hi = conf > self.loftr_conf
        kp0 = corr["keypoints0"].cpu().numpy()[hi]
        kp1 = corr["keypoints1"].cpu().numpy()[hi]
        res = self._decide(before.shape, after.shape, kp0, kp1, good_count=int(hi.sum()), backend="loftr")
        res.keypoints_before = res.keypoints_after = int(len(conf))
        return res

    def _match_sift(self, before_path, after_path) -> SceneMatchResult:
        before = self._load_gray(before_path)
        after = self._load_gray(after_path)
        if before is None or after is None:
            return SceneMatchResult(same_scene=True, available=False, backend="sift")
        before = cv2.createCLAHE(2.0, (8, 8)).apply(before)
        after = cv2.createCLAHE(2.0, (8, 8)).apply(after)
        kp_b, desc_b = self._sift.detectAndCompute(before, None)
        kp_a, desc_a = self._sift.detectAndCompute(after, None)
        n_b, n_a = len(kp_b), len(kp_a)
        if desc_b is None or desc_a is None or n_b < self.min_keypoints or n_a < self.min_keypoints:
            return self._uncertain("sift", keypoints_before=n_b, keypoints_after=n_a)

        def root(d):
            d = d.astype(np.float32); d /= np.maximum(np.sum(np.abs(d), axis=1, keepdims=True), 1e-12)
            return np.sqrt(d)

        raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(root(desc_b), root(desc_a), k=2)
        good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < self.ratio_test * n.distance]
        pts_b = np.float32([kp_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_a = np.float32([kp_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        res = self._decide(before.shape, after.shape, pts_b, pts_a, good_count=len(good), backend="sift")
        res.keypoints_before, res.keypoints_after = n_b, n_a
        return res

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    def _cache_key(self, kind: str, before_path, after_path) -> tuple:
        def stamp(path):
            try:
                stat = Path(path).stat()
                return (str(path), stat.st_size, int(stat.st_mtime))
            except OSError:
                return (str(path), 0, 0)

        return (kind, stamp(before_path), stamp(after_path))

    def _cache_get(self, key: tuple):
        value = self._pair_cache.get(key)
        if value is not None:
            self._pair_cache.move_to_end(key)
        return value

    def _cache_put(self, key: tuple, value):
        self._pair_cache[key] = value
        while len(self._pair_cache) > self._pair_cache_limit:
            self._pair_cache.popitem(last=False)
        return value

    def match(self, before_path: str | Path, after_path: str | Path) -> SceneMatchResult:
        backend = self._ensure_backend()
        if backend is None:
            return SceneMatchResult(same_scene=True, available=False, backend="none")
        key = self._cache_key("match", before_path, after_path)
        cached = self._cache_get(key)
        if cached is not None:
            return replace(cached)  # copy: callers may tweak fields (e.g. backend)
        try:
            if backend != "loftr":
                return replace(self._cache_put(key, self._match_sift(before_path, after_path)))

            result = self._match_loftr(before_path, after_path)
            if result.same_scene or result.uncertain or not self.second_opinion:
                return replace(self._cache_put(key, result))

            # LoFTR and SIFT fail on different things: LoFTR loses uniform
            # natural texture (a mown lawn gave it 8 inliers where SIFT found
            # 135), SIFT loses scenes whose appearance changed a lot. Only run
            # the fallback on the few pairs LoFTR rejects — a confident SIFT
            # homography then overrides it. Measured: rescues genuine pairs
            # without accepting any true different-place pair (those give SIFT
            # 0 inliers).
            if not self._try_sift():
                return replace(self._cache_put(key, result))
            fallback = self._match_sift(before_path, after_path)
            if (fallback.same_scene
                    and fallback.inliers >= self.second_opinion_min_inliers
                    and fallback.inlier_ratio >= self.second_opinion_min_ratio):
                fallback.backend = "loftr+sift"
                logger.info(
                    "SceneMatcher: LoFTR rejected the pair (%d inliers), SIFT overrode it (%d/%d)",
                    result.inliers, fallback.inliers, fallback.good_matches,
                )
                return replace(self._cache_put(key, fallback))
            return replace(self._cache_put(key, result))
        except Exception as exc:
            logger.warning("SceneMatcher (%s) failed on pair: %s", backend, exc)
            # Neuskutočnená kontrola sa nesmie počítať ako splnená; výsledok sa nekešuje,
            # aby opakovaný pokus mohol uspieť.
            return SceneMatchResult(same_scene=False, available=True, failed=True, backend=backend,
                                    reason="Zhodu miesta sa nepodarilo overiť.")

    def align_pair(self, before_path: str | Path, after_path: str | Path) -> dict | None:
        """Estimate the homography and warp `after` onto `before`.

        Returns {before_gray, after_warped, overlap_mask, homography, inliers}
        (all images at a common working resolution) or None if alignment fails.
        Used by the hybrid's aligned-diff change signal.
        """
        backend = self._ensure_backend()
        if backend is None:
            return None
        key = self._cache_key("align", before_path, after_path)
        cached = self._cache_get(key)
        if cached is not None:
            return cached  # read-only for all current consumers
        mult = 8 if backend == "loftr" else 1
        before = self._load_gray(before_path, multiple_of=mult)
        after = self._load_gray(after_path, multiple_of=mult)
        if before is None or after is None:
            return None
        try:
            if backend == "loftr":
                torch = self._torch
                t0 = torch.from_numpy(before).float()[None, None].to(self._device) / 255.0
                t1 = torch.from_numpy(after).float()[None, None].to(self._device) / 255.0
                with torch.no_grad():
                    corr = self._loftr({"image0": t0, "image1": t1})
                conf = corr["confidence"].cpu().numpy()
                hi = conf > self.loftr_conf
                pts_b = corr["keypoints0"].cpu().numpy()[hi]
                pts_a = corr["keypoints1"].cpu().numpy()[hi]
            else:
                b2 = cv2.createCLAHE(2.0, (8, 8)).apply(before)
                a2 = cv2.createCLAHE(2.0, (8, 8)).apply(after)
                kp_b, desc_b = self._sift.detectAndCompute(b2, None)
                kp_a, desc_a = self._sift.detectAndCompute(a2, None)
                if desc_b is None or desc_a is None:
                    return None

                def root(d):
                    d = d.astype(np.float32); d /= np.maximum(np.sum(np.abs(d), axis=1, keepdims=True), 1e-12)
                    return np.sqrt(d)

                raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(root(desc_b), root(desc_a), k=2)
                good = [m for pr in raw if len(pr) == 2 for m, n in [pr] if m.distance < self.ratio_test * n.distance]
                pts_b = np.float32([kp_b[m.queryIdx].pt for m in good])
                pts_a = np.float32([kp_a[m.trainIdx].pt for m in good])

            if len(pts_b) < 8:
                return None
            method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
            H, inlier_mask = cv2.findHomography(
                pts_a.reshape(-1, 1, 2), pts_b.reshape(-1, 1, 2),
                method=method, ransacReprojThreshold=self.ransac_reproj, maxIters=10000, confidence=0.999,
            )
            if H is None or not self._homography_sane(before.shape, after.shape, H):
                return None
            bh, bw = before.shape[:2]
            after_warped = cv2.warpPerspective(after, H, (bw, bh), flags=cv2.INTER_LINEAR)
            valid = cv2.warpPerspective(np.full(after.shape, 255, np.uint8), H, (bw, bh), flags=cv2.INTER_NEAREST)
            return self._cache_put(key, {
                "before_gray": before,
                "after_warped": after_warped,
                "overlap_mask": valid,
                "homography": H,
                "inliers": int(inlier_mask.sum()) if inlier_mask is not None else 0,
            })
        except Exception as exc:
            logger.warning("SceneMatcher.align_pair (%s) failed: %s", backend, exc)
            return None
