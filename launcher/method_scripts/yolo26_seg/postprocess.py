"""Postprocessing pipeline: filter, merge, refine, reject FP.

Simplified from the legacy 600-line monolith:
- 3-tier conf filter (micro/small/large) instead of 6 overlapping tiers.
- Fragment merge preserved for close-by instances.
- Blob rejection: only geometry-based (oversized + compact), no spatial position check.
- Spatial gravel filter disabled by default (can be re-enabled via config).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .types import _SimpleBoxes, _SimpleMasks, _SimpleResult


class InstancePostprocessor:
    """Single-pass postprocess pipeline for YOLO26-seg results."""

    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg

    # Peak bytes allowed for the dense [N, H, W] bool mask stack. A dense dump
    # (208 instances at 2448x3264) needs 1.55 GiB and used to raise MemoryError
    # mid-analysis; above this budget the masks are processed at a reduced
    # working resolution (boxes scaled to match, restored on the way out).
    #
    # 14.09.2026: порог поднят с 400 МБ до 2 ГБ. Прежнее значение подбиралось под
    # ноутбук с 8 ГБ ОЗУ и срабатывало даже на обычных сценах: 38 объектов на кадре
    # 4032x3024 требуют 463 МБ, и маски считались при 0.93 от разрешения — отсюда
    # ступенчатые края на сплошных областях (сцена «25 easy», окурки на щебне).
    # Качество масок при этом не страдало (IoU 0.913 против эталона), но визуально
    # заливка выглядела «квадратной». 2 ГБ покрывают ~165 объектов в полном разрешении
    # и безопасны даже на 8-гигабайтной машине: стек живёт недолго и только в этой функции.
    # Переопределяется через YOLO26_MASK_BUDGET_MB, если памяти действительно мало.
    MASK_STACK_BUDGET_BYTES = int(os.environ.get("YOLO26_MASK_BUDGET_MB", "2000")) * 1_000_000
    MASK_WORK_MIN_SIDE = 768

    def _fit_mask_budget(self, masks, boxes, image_shape):
        """Downscale the mask stack (and boxes) if it would exceed the budget."""
        n = int(masks.shape[0])
        h, w = image_shape
        if n == 0:
            return masks, boxes, image_shape, 1.0
        needed = n * h * w
        if needed <= self.MASK_STACK_BUDGET_BYTES:
            return masks, boxes, image_shape, 1.0
        scale = float(np.sqrt(self.MASK_STACK_BUDGET_BYTES / float(needed)))
        work_w = max(self.MASK_WORK_MIN_SIDE, int(round(w * scale)))
        work_h = max(self.MASK_WORK_MIN_SIDE, int(round(h * scale)))
        scale_x, scale_y = work_w / float(w), work_h / float(h)
        resized = np.zeros((n, work_h, work_w), dtype=bool)
        for i in range(n):
            src = masks[i]
            src = src if src.dtype == bool else src > 0.5
            resized[i] = cv2.resize(
                src.astype(np.uint8), (work_w, work_h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        scaled_boxes = boxes.astype(np.float32).copy()
        scaled_boxes[:, [0, 2]] *= scale_x
        scaled_boxes[:, [1, 3]] *= scale_y
        return resized, scaled_boxes, (work_h, work_w), (scale_x, scale_y)

    def run(self, result: _SimpleResult, image_shape: tuple[int, int],
            image: np.ndarray | None = None) -> _SimpleResult:
        h, w = image_shape
        boxes = result.boxes.xyxy
        confs = result.boxes.conf
        cls_ids = result.boxes.cls
        masks = result.masks.data

        if boxes.shape[0] == 0:
            return self._empty(h, w)

        # Keep the whole pipeline self-consistent at the working resolution;
        # `image_shape` below refers to that working shape, and area thresholds
        # (`_scaled_px`) scale with it automatically.
        masks, boxes, image_shape, box_scale = self._fit_mask_budget(masks, boxes, image_shape)
        h, w = image_shape

        # 1. Area + confidence filter (3 tiers)
        keep = self._filter_by_area_and_conf(masks, confs, image_shape)
        if not keep:
            return self._empty(h, w)
        keep_set = set(keep)
        dropped = [i for i in range(boxes.shape[0]) if i not in keep_set]
        k = np.asarray(keep, dtype=np.int32)
        if self._cfg.get("merge_touching", False) and self._cfg.get("merge_touching_rescue_low_conf", False) and dropped:
            rescue = (boxes[dropped].astype(np.float32), confs[dropped], cls_ids[dropped], masks[dropped])
        else:
            rescue = None
        boxes = boxes[k].astype(np.float32)
        confs = confs[k].astype(np.float32)
        cls_ids = cls_ids[k].astype(np.float32)
        masks = masks[k].astype(bool, copy=False)  # fancy indexing already copied
        if rescue is not None:
            self._attach_to_anchors(boxes, confs, cls_ids, masks, *rescue, image_shape)

        # 2. Merge fragment instances (split pieces of the same object)
        if self._cfg.get("merge_fragment_masks", True) and masks.shape[0] > 1:
            boxes, confs, cls_ids, masks = self._merge_fragments(
                boxes, confs, cls_ids, masks, image_shape
            )

        # 3. Refine mask geometry (clip to box, light erosion)
        masks = self._refine_masks(boxes, masks)
        if self._cfg.get("fill_mask_holes", False):
            self._fill_holes(masks, float(self._cfg.get("fill_mask_holes_max_fraction", 0.25)))

        # 4. Drop instances that shrank below min_area after refinement
        min_area = self._scaled_px("min_mask_area_px", image_shape)
        keep2 = [i for i in range(masks.shape[0]) if int(np.count_nonzero(masks[i])) >= min_area]
        if not keep2:
            return self._empty(h, w)
        k2 = np.asarray(keep2, dtype=np.int32)
        boxes, confs, cls_ids, masks = boxes[k2], confs[k2], cls_ids[k2], masks[k2]

        # 5. Reject false positives (oversized blobs, compact pebbles, specks)
        boxes, confs, cls_ids, masks = self._reject_fp(boxes, confs, cls_ids, masks, image_shape)

        # 5b. Reject large low-texture blobs (needs the pixels, not just shapes)
        if image is not None and self._cfg.get("reject_flat_blobs", True):
            boxes, confs, cls_ids, masks = self._reject_flat_blobs(
                boxes, confs, cls_ids, masks, image_shape, image
            )

        # 6. Cap max detections
        max_det = max(1, int(self._cfg["max_det"]))
        if boxes.shape[0] > max_det:
            order = np.argsort(confs)[::-1][:max_det]
            boxes, confs, cls_ids, masks = boxes[order], confs[order], cls_ids[order], masks[order]

        # Restore box coordinates to the original image resolution if the mask
        # pipeline ran downscaled. Masks stay at the working resolution and are
        # upscaled per instance by viz.iter_instance_masks (memory-safe).
        if box_scale != 1.0 and boxes.shape[0]:
            scale_x, scale_y = box_scale
            boxes = boxes.astype(np.float32).copy()
            boxes[:, [0, 2]] /= scale_x
            boxes[:, [1, 3]] /= scale_y

        return _SimpleResult(_SimpleBoxes(boxes, confs, cls_ids), _SimpleMasks(masks))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _area_scale(self, image_shape: tuple[int, int]) -> float:
        ref = max(1.0, float(self._cfg.get("area_threshold_reference_side", 1024)))
        return (max(image_shape[0], image_shape[1]) / ref) ** 2

    def _scaled_px(self, key: str, image_shape: tuple[int, int], fallback: int = 0) -> int:
        base = int(self._cfg.get(key, fallback))
        return max(1, int(round(base * self._area_scale(image_shape))))

    def _empty(self, height: int, width: int) -> _SimpleResult:
        empty = np.empty((0,), dtype=np.float32)
        return _SimpleResult(
            _SimpleBoxes(np.empty((0, 4), dtype=np.float32), empty, empty),
            _SimpleMasks(np.zeros((0, height, width), dtype=bool)),
        )

    # ------------------------------------------------------------------
    # 1. Area + confidence filter
    # ------------------------------------------------------------------

    def _filter_by_area_and_conf(
        self,
        masks: np.ndarray,
        confs: np.ndarray,
        image_shape: tuple[int, int],
    ) -> list[int]:
        cfg = self._cfg
        scale = self._area_scale(image_shape)

        def sp(key: str, fb: int = 0) -> int:
            return max(1, int(round(int(cfg.get(key, fb)) * scale)))

        min_area = sp("min_mask_area_px", 55)
        micro_area = max(min_area, sp("micro_object_area_px", 100))
        tiny_area = max(micro_area + 1, sp("tiny_object_area_px", 280))
        large_area = max(tiny_area + 1, sp("large_object_area_px", 3200))

        micro_conf = float(cfg.get("micro_object_confidence_threshold", 0.05))
        tiny_conf = float(cfg.get("tiny_object_confidence_threshold", 0.20))
        large_conf = float(cfg["confidence_threshold"])

        huge_frac = float(cfg.get("huge_object_mask_image_fraction", 0.15))
        huge_conf_val = float(cfg.get("huge_object_confidence_threshold", 0.55))
        over_frac = float(cfg.get("oversized_object_mask_image_fraction", 0.20))
        over_conf = float(cfg.get("oversized_object_confidence_threshold", 0.70))
        image_area = max(1, image_shape[0] * image_shape[1])

        keep: list[int] = []
        for i, mask in enumerate(masks):
            area = int(np.count_nonzero(mask))
            if area < min_area:
                continue
            conf = float(confs[i])
            if area >= large_area:
                req = large_conf
            elif area >= tiny_area:
                req = tiny_conf
            else:
                req = micro_conf
            frac = area / image_area
            if frac >= over_frac:
                req = max(req, over_conf)
            elif frac >= huge_frac:
                req = max(req, huge_conf_val)
            if conf >= req:
                keep.append(i)
        return keep

    # ------------------------------------------------------------------
    # 2. Fragment merge
    # ------------------------------------------------------------------

    def _merge_fragments(
        self,
        boxes: np.ndarray,
        confs: np.ndarray,
        cls_ids: np.ndarray,
        masks: np.ndarray,
        image_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self._cfg
        iou_thresh = float(cfg.get("merge_mask_iou_threshold", 0.15))
        gap_px = float(cfg.get("merge_box_gap_px", 28))
        image_area = max(1, image_shape[0] * image_shape[1])
        max_combined = float(cfg.get("merge_max_combined_mask_image_fraction", 0.12))
        large_frac = float(cfg.get("merge_large_mask_image_fraction", 0.08))
        large_min_iou = float(cfg.get("merge_large_mask_min_iou", 0.40))
        # YOLO26_MERGE_TOUCHING: medzera boxov bola v absolútnych px (28 px aj na 4032 px
        # fotke, kde je objekt ~4x väčší), preto sa škáluje so stranou snímky. Polomer
        # dilatácie pre test dotyku sa škáluje rovnako; 0 = test dotyku vypnutý.
        touch_px = 0
        if cfg.get("merge_touching", False):
            gap_px *= self._side_scale(image_shape)
            touch_px = self._touch_radius(image_shape)

        active = np.ones(boxes.shape[0], dtype=bool)
        m_boxes = boxes.copy()
        m_confs = confs.copy()
        m_cls = cls_ids.copy()
        m_masks = masks.copy()

        changed = True
        while changed:
            changed = False
            active_idx = np.flatnonzero(active)
            for ai, i in enumerate(active_idx):
                for j in active_idx[ai + 1:]:
                    if int(m_cls[i]) != int(m_cls[j]):
                        continue
                    if not self._should_merge(
                        m_masks[i], m_masks[j], m_boxes[i], m_boxes[j],
                        iou_thresh, gap_px, max_combined, large_frac, large_min_iou, image_area,
                        touch_px,
                    ):
                        continue
                    m_masks[i] = np.logical_or(m_masks[i], m_masks[j])
                    m_boxes[i] = self._box_from_mask(m_masks[i], m_boxes[i])
                    m_confs[i] = max(float(m_confs[i]), float(m_confs[j]))
                    active[j] = False
                    changed = True
                    break
                if changed:
                    break

        ai = np.flatnonzero(active)
        return m_boxes[ai], m_confs[ai], m_cls[ai], m_masks[ai]

    def _should_merge(
        self,
        mask_a: np.ndarray,
        mask_b: np.ndarray,
        box_a: np.ndarray,
        box_b: np.ndarray,
        iou_thresh: float,
        gap_px: float,
        max_combined: float,
        large_frac: float,
        large_min_iou: float,
        image_area: int,
        touch_px: int = 0,
    ) -> bool:
        union_mask = np.logical_or(mask_a, mask_b)
        combined_area = int(np.count_nonzero(union_mask))
        if combined_area / image_area > max_combined:
            return False
        area_a = int(np.count_nonzero(mask_a))
        area_b = int(np.count_nonzero(mask_b))
        inter = int(np.count_nonzero(np.logical_and(mask_a, mask_b)))
        miou = float(inter / max(combined_area, 1))
        if area_a / image_area >= large_frac or area_b / image_area >= large_frac:
            return miou >= large_min_iou
        if miou >= iou_thresh:
            return True
        box_gap = self._box_gap(box_a, box_b)
        if box_gap > gap_px:
            return False
        if miou >= 0.04:
            return True
        # Úlomky jedného objektu sa často len dotýkajú (IoU 0) — bez tohto testu sa nikdy
        # nezlúčia. Dilatuje sa menšia maska, aby veľká nenafúkla oblasť testu.
        if touch_px > 0 and box_gap <= touch_px + 1:
            if area_a <= area_b:
                return self._masks_touch(mask_a, box_a, mask_b, touch_px)
            return self._masks_touch(mask_b, box_b, mask_a, touch_px)
        return False

    def _attach_to_anchors(self, boxes, confs, cls_ids, masks,
                           f_boxes, f_confs, f_cls, f_masks, image_shape) -> None:
        """OR-ne úlomky `f_*` do dotýkajúcej sa istej inštancie (masky a boxy na mieste).

        Použité pre inštancie, ktoré krok 1 vyradil pre nízku istotu na svoju veľkosť
        (merge_touching_rescue_low_conf). Osamotený úlomok bez istého suseda ostáva vyradený.
        """
        anchor_conf = self._cfg.get("merge_touching_anchor_min_confidence")
        anchor_conf = float(self._cfg["confidence_threshold"] if anchor_conf is None else anchor_conf)
        radius = self._touch_radius(image_shape)
        if radius <= 0 or boxes.shape[0] == 0:
            return
        # Úlomok, ktorý z väčšej časti leží v kotve, je opakovaná detekcia toho istého objektu,
        # nie chýbajúci kúsok: nič nové nepridá, len rozkolíše okraj a zväčší box kotvy
        # (26.10.2026). None = bez kontroly.
        max_overlap = self._cfg.get("merge_touching_rescue_max_overlap")
        min_conf = float(self._cfg.get("merge_touching_rescue_min_confidence") or 0.0)
        anchors = sorted((j for j in range(boxes.shape[0]) if float(confs[j]) >= anchor_conf),
                         key=lambda j: -float(confs[j]))
        if not anchors:
            return
        areas = {j: int(np.count_nonzero(masks[j])) for j in anchors}
        f_areas = [int(np.count_nonzero(m)) for m in f_masks]
        for i in sorted(range(len(f_areas)), key=lambda i: f_areas[i]):
            if f_areas[i] == 0 or float(f_confs[i]) < min_conf:
                continue
            for j in anchors:
                if areas[j] <= f_areas[i] or int(cls_ids[j]) != int(f_cls[i]):
                    continue
                if self._box_gap(f_boxes[i], boxes[j]) > radius + 1:
                    continue
                if not self._masks_touch(f_masks[i], f_boxes[i], masks[j], radius):
                    continue
                if max_overlap is not None:
                    inside = int(np.count_nonzero(f_masks[i] & masks[j]))
                    if inside > float(max_overlap) * f_areas[i]:
                        break  # duplikát kotvy — zahodiť
                masks[j] |= f_masks[i]
                boxes[j] = np.array(
                    [
                        min(f_boxes[i][0], boxes[j][0]), min(f_boxes[i][1], boxes[j][1]),
                        max(f_boxes[i][2], boxes[j][2]), max(f_boxes[i][3], boxes[j][3]),
                    ],
                    dtype=np.float32,
                )
                areas[j] = int(np.count_nonzero(masks[j]))
                break

    def _side_scale(self, image_shape: tuple[int, int]) -> float:
        """Lineárna mierka strany voči referenčnej strane (odmocnina z _area_scale)."""
        return float(np.sqrt(self._area_scale(image_shape)))

    def _touch_radius(self, image_shape: tuple[int, int]) -> int:
        base = float(self._cfg.get("merge_touching_dilate_px", 3))
        if base <= 0:
            return 0
        return max(1, int(round(base * self._side_scale(image_shape))))

    def _masks_touch(
        self, small: np.ndarray, small_box: np.ndarray, other: np.ndarray, radius: int
    ) -> bool:
        """Dotýka sa `other` masky `small` po jej dilatácii o `radius` px?

        Počíta sa len vo výreze okolo boxu menšej masky, nie na celej snímke.
        """
        h, w = small.shape[:2]
        pad = radius + 2
        x1 = max(0, int(np.floor(small_box[0])) - pad)
        y1 = max(0, int(np.floor(small_box[1])) - pad)
        x2 = min(w, int(np.floor(small_box[2])) + 1 + pad)
        y2 = min(h, int(np.floor(small_box[3])) + 1 + pad)
        if x2 <= x1 or y2 <= y1:
            return False
        crop_small = small[y1:y2, x1:x2]
        if not crop_small.any():
            return False
        crop_other = other[y1:y2, x1:x2]
        if not crop_other.any():
            return False
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        grown = cv2.dilate(crop_small.astype(np.uint8), kernel, iterations=1).astype(bool)
        return bool(np.any(grown & crop_other))

    def _box_gap(self, a: np.ndarray, b: np.ndarray) -> float:
        dx = max(0.0, float(b[0] - a[2]), float(a[0] - b[2]))
        dy = max(0.0, float(b[1] - a[3]), float(a[1] - b[3]))
        return float(np.hypot(dx, dy))

    def _box_from_mask(self, mask: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return fallback.astype(np.float32, copy=True)
        return np.array(
            [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
            dtype=np.float32,
        )

    def _reject_flat_blobs(self, boxes, confs, cls_ids, masks, image_shape, image):
        """Drop large instances whose interior has almost no texture.

        Grass, asphalt and sky occasionally get segmented as one big "trash"
        region. Size alone cannot identify these (a real litter patch can cover
        8% of the frame), but texture can: over 20 annotated scenes, instances
        larger than 2.5% of the frame split cleanly by Canny edge density —
        genuine litter p10 = 0.228 vs false blobs p90 = 0.158.
        """
        if masks.shape[0] == 0:
            return boxes, confs, cls_ids, masks

        h, w = image_shape
        if image.shape[0] != h or image.shape[1] != w:
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        edges = cv2.Canny(gray, 60, 160)

        min_area = float(self._cfg.get("reject_flat_blob_min_area_fraction", 0.025)) * h * w
        max_edge = float(self._cfg.get("reject_flat_blob_max_edge_density", 0.19))
        keep_conf = float(self._cfg.get("reject_flat_blob_keep_confidence", 0.85))

        keep = []
        for i in range(masks.shape[0]):
            mask = masks[i]
            area = int(np.count_nonzero(mask))
            if area < min_area or float(confs[i]) >= keep_conf:
                keep.append(i)
                continue
            if float(edges[mask].mean()) / 255.0 >= max_edge:
                keep.append(i)
        if len(keep) == masks.shape[0]:
            return boxes, confs, cls_ids, masks
        if not keep:
            return (boxes[:0], confs[:0], cls_ids[:0], masks[:0])
        k = np.asarray(keep, dtype=np.int32)
        return boxes[k], confs[k], cls_ids[k], masks[k]

    # ------------------------------------------------------------------
    # 3. Mask refinement
    # ------------------------------------------------------------------

    def _refine_masks(self, boxes: np.ndarray, masks: np.ndarray) -> np.ndarray:
        if masks.size == 0 or not self._cfg.get("mask_refinement", True):
            return masks
        out = np.zeros_like(masks, dtype=bool)
        for i, (box, mask) in enumerate(zip(boxes, masks)):
            out[i] = self._refine_one(mask, box)
        return out

    def _refine_one(self, mask: np.ndarray, box: np.ndarray) -> np.ndarray:
        cfg = self._cfg
        working = mask.astype(bool, copy=True)
        area = int(np.count_nonzero(working))
        image_shape = working.shape[:2]
        medium_area = self._scaled_px("mask_erode_medium_area_px", image_shape, 500)
        if area < medium_area:
            return working
        if cfg.get("mask_clip_to_box", True):
            inset = max(0, int(cfg.get("mask_box_inset_px", 0)))
            h, w = working.shape
            x1 = int(np.clip(int(box[0]) + inset, 0, w - 1))
            y1 = int(np.clip(int(box[1]) + inset, 0, h - 1))
            # Pravý/dolný okraj boxu je vrátane: box z _box_from_mask nesie index posledného
            # pixelu a ultralytics crop_mask drží stĺpce c < x2, teda aj floor(x2) pri
            # neceločíselnom x2. Pôvodné int(box[2]) ako koniec rezu zahadzovalo posledný
            # riadok a stĺpec masky (26.10.2026).
            x2 = int(np.clip(int(np.floor(box[2])) + 1 - inset, x1 + 1, w))
            y2 = int(np.clip(int(np.floor(box[3])) + 1 - inset, y1 + 1, h))
            clipped = np.zeros_like(working)
            clipped[y1:y2, x1:x2] = working[y1:y2, x1:x2]
            working = clipped
        erode_px = max(0, int(cfg.get("mask_erode_px", 0)))
        large_area = max(medium_area + 1, self._scaled_px("mask_erode_large_area_px", image_shape, 1200))
        key = "mask_erode_large_px" if area >= large_area else "mask_erode_medium_px"
        erode_px = max(erode_px, int(cfg.get(key, erode_px)))
        if erode_px > 0 and np.any(working):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
            working = cv2.erode(working.astype(np.uint8), kernel, iterations=1).astype(bool)
        return working

    def _fill_holes(self, masks: np.ndarray, max_fraction: float) -> None:
        """Zaplní uzavreté diery v maske inštancie (na mieste).

        Diera = súvislá oblasť mimo masky, ktorá sa nedotýka okraja boxu (4-susednosť),
        s plochou najviac `max_fraction` plochy inštancie. Model občas vynechá lesklé
        miesto alebo etiketu vo vnútri objektu.
        """
        for i in range(masks.shape[0]):
            mask = masks[i]
            rows = np.flatnonzero(mask.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(mask.any(axis=0))
            y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            crop = mask[y0:y1, x0:x1]
            inv = np.pad(~crop, 1, constant_values=True).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            if n <= 2:
                continue
            outside = labels[0, 0]
            limit = max_fraction * float(np.count_nonzero(crop))
            fill = np.zeros(n, dtype=bool)
            for k in range(1, n):
                if k != outside and stats[k, cv2.CC_STAT_AREA] <= limit:
                    fill[k] = True
            if fill.any():
                crop |= fill[labels[1:-1, 1:-1]]

    # ------------------------------------------------------------------
    # 4. FP rejection
    # ------------------------------------------------------------------

    def _reject_fp(
        self,
        boxes: np.ndarray,
        confs: np.ndarray,
        cls_ids: np.ndarray,
        masks: np.ndarray,
        image_shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._cfg.get("merge_touching", False):
            keep = self._reject_fp_keep_attached(boxes, confs, cls_ids, masks, image_shape)
        else:
            keep = [
                i
                for i in range(boxes.shape[0])
                if not self._is_fp(masks[i], boxes[i], float(confs[i]), image_shape)
            ]
        if not keep:
            h, w = image_shape
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.zeros((0, h, w), dtype=bool),
            )
        k = np.asarray(keep, dtype=np.int32)
        return boxes[k], confs[k], cls_ids[k], masks[k]

    def _reject_fp_keep_attached(self, boxes, confs, cls_ids, masks, image_shape) -> list[int]:
        """Ako _is_fp, ale malý úlomok pri istom väčšom objekte sa nemaže, pripojí sa.

        Filtre kamienkov a smietok súdia inštanciu osamote. Kúsok objektu, ktorý detektor
        oddelil s nízkou istotou, je pre ne na nerozoznanie od kamienka, hoci sa dotýka
        veľkého objektu s vysokou istotou. Taký kúsok sa OR-uje do masky toho objektu
        (masky a boxy sa menia na mieste) a sám ako inštancia zanikne. Blob-filtre
        (veľké pozadie) výnimku nemajú.
        """
        n = boxes.shape[0]
        blob_fp = [self._is_blob_fp(masks[i], boxes[i], float(confs[i]), image_shape) for i in range(n)]
        compact_fp = [
            (not blob_fp[i]) and self._is_compact_fp(masks[i], boxes[i], float(confs[i]), image_shape)
            for i in range(n)
        ]
        anchor_conf = self._cfg.get("merge_touching_anchor_min_confidence")
        if anchor_conf is None:
            anchor_conf = self._cfg["confidence_threshold"]
        anchor_conf = float(anchor_conf)
        radius = self._touch_radius(image_shape)
        areas = [int(np.count_nonzero(masks[i])) for i in range(n)]
        anchors = sorted(
            (j for j in range(n) if not blob_fp[j] and not compact_fp[j] and float(confs[j]) >= anchor_conf),
            key=lambda j: -float(confs[j]),
        )
        if radius > 0 and anchors:
            # Najprv menšie úlomky; kotva sa pripojením zväčší, ale ostáva kotvou.
            for i in sorted((i for i in range(n) if compact_fp[i]), key=lambda i: areas[i]):
                for j in anchors:
                    if areas[j] <= areas[i] or int(cls_ids[j]) != int(cls_ids[i]):
                        continue
                    if self._box_gap(boxes[i], boxes[j]) > radius + 1:
                        continue
                    if not self._masks_touch(masks[i], boxes[i], masks[j], radius):
                        continue
                    masks[j] |= masks[i]
                    boxes[j] = np.array(
                        [
                            min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1]),
                            max(boxes[i][2], boxes[j][2]), max(boxes[i][3], boxes[j][3]),
                        ],
                        dtype=np.float32,
                    )
                    areas[j] = int(np.count_nonzero(masks[j]))
                    break
        return [i for i in range(n) if not blob_fp[i] and not compact_fp[i]]

    def _is_fp(
        self, mask: np.ndarray, box: np.ndarray, conf: float, image_shape: tuple[int, int]
    ) -> bool:
        return self._is_blob_fp(mask, box, conf, image_shape) or self._is_compact_fp(
            mask, box, conf, image_shape
        )

    def _is_blob_fp(
        self, mask: np.ndarray, box: np.ndarray, conf: float, image_shape: tuple[int, int]
    ) -> bool:
        cfg = self._cfg
        if not cfg.get("reject_background_blobs", True):
            return False
        h, w = image_shape
        image_area = max(1, h * w)
        mask_area = int(np.count_nonzero(mask))
        if mask_area <= 0:
            return False
        box_w = max(0.0, float(box[2] - box[0]))
        box_h = max(0.0, float(box[3] - box[1]))
        bbox_area = box_w * box_h
        if bbox_area <= 0:
            return False
        fill = mask_area / bbox_area
        mask_frac = mask_area / image_area
        bbox_frac = bbox_area / image_area

        over_frac = float(cfg.get("oversized_object_mask_image_fraction", 0.20))
        over_conf = float(cfg.get("oversized_object_confidence_threshold", 0.70))
        huge_frac = float(cfg.get("huge_object_mask_image_fraction", 0.15))
        huge_conf = float(cfg.get("huge_object_confidence_threshold", 0.55))
        keep_conf = float(cfg.get("reject_blob_keep_confidence", 0.40))

        if mask_frac >= over_frac and conf < over_conf:
            return True
        if mask_frac >= huge_frac and conf < huge_conf:
            return True
        if conf >= keep_conf:
            return False

        large_frac = float(cfg.get("reject_blob_large_mask_image_fraction", 0.025))
        large_max_conf = float(cfg.get("reject_blob_large_mask_max_confidence", 0.35))
        large_min_fill = float(cfg.get("reject_blob_large_mask_min_fill_ratio", 0.50))
        if mask_frac >= large_frac and fill >= large_min_fill and conf < large_max_conf:
            return True

        classic_frac = float(cfg.get("reject_blob_classic_min_mask_image_fraction", 0.10))
        min_fill = float(cfg.get("reject_blob_min_mask_fill_ratio", 0.68))
        min_bbox_frac = float(cfg.get("reject_blob_min_bbox_image_fraction", 0.010))
        min_mask_frac = float(cfg.get("reject_blob_min_mask_image_fraction", 0.015))
        if (
            fill >= min_fill
            and mask_frac >= classic_frac
            and (bbox_frac >= min_bbox_frac or mask_frac >= min_mask_frac)
        ):
            return True

        return (
            bbox_frac >= min_bbox_frac * 1.5
            and fill >= min_fill - 0.08
            and mask_frac >= classic_frac
            and conf < 0.28
        )

    def _is_compact_fp(
        self, mask: np.ndarray, box: np.ndarray, conf: float, image_shape: tuple[int, int]
    ) -> bool:
        cfg = self._cfg
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return False
        mask_area = int(ys.size)
        box_w = max(1.0, float(box[2] - box[0]))
        box_h = max(1.0, float(box[3] - box[1]))
        fill = mask_area / (box_w * box_h)

        # Geometry-based compact pebble filter (no spatial position check)
        if cfg.get("reject_compact_pebbles", True):
            max_area = self._scaled_px("reject_compact_pebble_max_area_px", image_shape, 10000)
            if (
                mask_area <= max_area
                and conf < float(cfg.get("reject_compact_pebble_max_confidence", 0.25))
                and fill >= float(cfg.get("reject_compact_pebble_min_fill_ratio", 0.60))
            ):
                return True

        # Low-confidence speck filter
        if cfg.get("reject_low_conf_specks", True):
            max_area = self._scaled_px("reject_speck_max_area_px", image_shape, 6000)
            if mask_area <= max_area and conf < float(cfg.get("reject_speck_max_confidence", 0.12)):
                return True

        # Optional spatial gravel filter (off by default, breaks dense scenes)
        if cfg.get("reject_gravel_pebbles", False):
            max_area = self._scaled_px("reject_gravel_max_area_px", image_shape, 10000)
            if mask_area <= max_area:
                h, w = image_shape
                cx = float(xs.mean()) / max(w, 1)
                cy = float(ys.mean()) / max(h, 1)
                if (
                    cx <= float(cfg.get("reject_gravel_max_cx_fraction", 0.17))
                    and cy <= float(cfg.get("reject_gravel_max_cy_fraction", 0.30))
                    and conf < float(cfg.get("reject_gravel_max_confidence", 0.34))
                    and fill >= float(cfg.get("reject_gravel_min_fill_ratio", 0.58))
                ):
                    return True

        return False
