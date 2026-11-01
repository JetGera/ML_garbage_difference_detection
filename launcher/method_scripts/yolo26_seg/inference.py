"""Core inference functions: single-pass predict with batched tiling.

Key improvements over the legacy monolith:
- One forward pass per image (no recall pass).
- Tiles are batched (tile_batch_size) for GPU efficiency.
- Full-frame masks created only for instances that survive NMS (compact storage).
- NMS via torchvision.ops.nms when available, numpy fallback otherwise.
- Optional small-image upscale disabled by default.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

import cv2
import numpy as np

from .types import _SimpleBoxes, _SimpleMasks, _SimpleResult

try:
    import torch
except ImportError:
    torch = None

try:
    from torchvision.ops import nms as _tv_nms
    _HAS_TV_NMS = True
except ImportError:
    _HAS_TV_NMS = False


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_predict(
    model: Any,
    image: np.ndarray,
    device: str,
    class_ids: list[int] | None,
    cfg: dict,
) -> tuple[_SimpleResult, float, int]:
    """Run inference on one image. Returns (result, elapsed_ms, tile_count)."""
    original_shape = image.shape[:2]
    inference_image, upscale_scale = _maybe_upscale(image, cfg)

    start = perf_counter()
    if _should_use_tiling(inference_image, cfg):
        result, tile_count = _predict_tiled(model, inference_image, device, class_ids, cfg)
    else:
        result = _predict_single(model, inference_image, device, class_ids, cfg)
        tile_count = 1
    elapsed_ms = (perf_counter() - start) * 1000.0

    if upscale_scale != 1.0:
        result = _remap_to_shape(result, upscale_scale, original_shape)

    return result, elapsed_ms, tile_count


# ---------------------------------------------------------------------------
# Tiling decision + upscale
# ---------------------------------------------------------------------------

def _should_use_tiling(image: np.ndarray, cfg: dict) -> bool:
    mode = str(cfg.get("tile_inference_mode", "auto")).strip().lower()
    if mode in {"off", "false", "0"}:
        return False
    if mode in {"always", "on", "true", "1"}:
        return True
    min_side = max(1, int(cfg.get("tile_min_image_side", 1600)))
    return max(image.shape[:2]) >= min_side


def _maybe_upscale(image: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    if not bool(cfg.get("small_image_upscale", False)):
        return image, 1.0
    min_side = max(512, int(cfg.get("min_inference_image_side", 1920)))
    max_side = max(image.shape[:2])
    if max_side >= min_side:
        return image, 1.0
    scale = min_side / float(max_side)
    h, w = image.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC), scale


# ---------------------------------------------------------------------------
# Non-tiled (single predict)
# ---------------------------------------------------------------------------

def _predict_single(
    model: Any,
    image: np.ndarray,
    device: str,
    class_ids: list[int] | None,
    cfg: dict,
) -> _SimpleResult:
    conf = float(cfg.get("predict_confidence_floor", 0.05))
    use_retina = (
        bool(cfg.get("retina_masks", True))
        and max(image.shape[:2]) <= max(512, int(cfg.get("retina_masks_max_image_side", 2048)))
    )
    results = model.predict(
        source=image,
        device=device,
        imgsz=int(cfg.get("image_size", 1280)),
        conf=conf,
        iou=float(cfg.get("iou_threshold", 0.45)),
        max_det=int(cfg.get("max_det", 300)),
        classes=class_ids,
        retina_masks=use_retina,
        verbose=False,
    )
    if not results:
        return _empty_result(*image.shape[:2])
    return _wrap_yolo_result(results[0], image.shape[:2])


# ---------------------------------------------------------------------------
# Batched tiled predict
# ---------------------------------------------------------------------------

def _predict_tiled(
    model: Any,
    image: np.ndarray,
    device: str,
    class_ids: list[int] | None,
    cfg: dict,
    confidence: float | None = None,
    max_instance_area: int | None = None,
) -> tuple[_SimpleResult, int]:
    detections, tile_count = collect_tile_detections(
        model, image, device, class_ids, cfg, confidence, max_instance_area
    )
    return finalize_tiled(detections, cfg), tile_count


def collect_tile_detections(
    model: Any,
    image: np.ndarray,
    device: str,
    class_ids: list[int] | None,
    cfg: dict,
    confidence: float | None = None,
    max_instance_area: int | None = None,
) -> tuple[dict, int]:
    """Inferencia po dlaždiciach bez NMS: detekcie všetkých dlaždíc v súradniciach snímky."""
    height, width = image.shape[:2]
    tile_size = max(128, int(cfg.get("tile_size", 1280)))
    overlap_ratio = float(cfg.get("tile_overlap_ratio", 0.30))
    overlap_px = max(0, int(tile_size * overlap_ratio))
    stride = max(32, tile_size - overlap_px)
    tile_imgsz = max(128, int(cfg.get("tile_predict_image_size", tile_size)))
    max_tiles = max(1, int(cfg.get("tile_max_tiles", 500)))
    min_mask_area = max(0, int(cfg.get("tile_min_mask_area_px", cfg.get("min_mask_area_px", 55))))
    batch_size = max(1, int(cfg.get("tile_batch_size", 4)))
    conf = confidence if confidence is not None else float(cfg.get("predict_confidence_floor", 0.05))
    iou = float(cfg.get("iou_threshold", 0.45))
    max_det = int(cfg.get("max_det", 300))

    y_starts = _build_tile_starts(height, tile_size, stride)
    x_starts = _build_tile_starts(width, tile_size, stride)
    tiles: list[tuple[int, int, int, int]] = [
        (y0, x0, min(height, y0 + tile_size), min(width, x0 + tile_size))
        for y0 in y_starts
        for x0 in x_starts
    ]

    if len(tiles) > max_tiles:
        raise RuntimeError(f"Tile inference aborted: tile limit exceeded ({len(tiles)} > {max_tiles})")

    all_boxes: list[np.ndarray] = []
    all_confs: list[float] = []
    all_cls: list[float] = []
    # Compact masks: (y, x, crop) — the mask cut to its own bounding box, with the
    # crop's top-left corner in frame coordinates. Kept until after NMS. A view into
    # the tile's stack would keep the whole [N, 1280, 1280] array of that tile alive
    # (up to 490 MB each, times 15 tiles), so the crop is copied out.
    compact_masks: list[tuple[int, int, np.ndarray]] = []
    # Dlaždica, z ktorej detekcia pochádza (y0, x0, y1, x1) — pre zjednotenie masiek pri NMS.
    all_tiles: list[tuple[int, int, int, int]] = []

    for batch_start in range(0, len(tiles), batch_size):
        batch_tiles = tiles[batch_start : batch_start + batch_size]

        # Pad all tiles to (tile_size, tile_size) for uniform GPU batching.
        # Padded region is zeros; masks are cropped to actual_h×actual_w after predict.
        padded: list[np.ndarray] = []
        for y0, x0, y1, x1 in batch_tiles:
            tile_img = image[y0:y1, x0:x1]
            th, tw = tile_img.shape[:2]
            if th < tile_size or tw < tile_size:
                pad = np.zeros((tile_size, tile_size, image.shape[2]), dtype=image.dtype)
                pad[:th, :tw] = tile_img
                padded.append(pad)
            else:
                padded.append(tile_img)

        batch_results = model.predict(
            source=padded,
            device=device,
            imgsz=tile_imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            classes=class_ids,
            retina_masks=True,
            verbose=False,
        )

        for (y0, x0, y1, x1), tile_result in zip(batch_tiles, batch_results):
            tile_h, tile_w = y1 - y0, x1 - x0
            boxes_arr, confs_arr, cls_arr = _extract_boxes_data(tile_result)
            # Masks come back at (tile_size, tile_size) due to padding; crop to actual
            masks_arr = _extract_mask_data(tile_result, (tile_size, tile_size))

            n = min(boxes_arr.shape[0], masks_arr.shape[0])
            for idx in range(n):
                tile_mask = masks_arr[idx, :tile_h, :tile_w]
                area = int(np.count_nonzero(tile_mask))
                if area < min_mask_area:
                    continue
                if max_instance_area is not None and area > max_instance_area:
                    continue
                box = boxes_arr[idx].astype(np.float32, copy=True)
                box[[0, 2]] = np.clip(box[[0, 2]] + x0, 0, width - 1)
                box[[1, 3]] = np.clip(box[[1, 3]] + y0, 0, height - 1)
                all_boxes.append(box)
                all_confs.append(float(confs_arr[idx]))
                all_cls.append(float(cls_arr[idx]))
                rows = np.flatnonzero(tile_mask.any(axis=1))
                cols = np.flatnonzero(tile_mask.any(axis=0))
                if rows.size:
                    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
                else:
                    r0 = r1 = c0 = c1 = 0
                compact_masks.append((y0 + r0, x0 + c0, tile_mask[r0:r1, c0:c1].copy()))
                all_tiles.append((y0, x0, y1, x1))

    detections = {
        "shape": (height, width),
        "boxes": np.vstack(all_boxes).astype(np.float32) if all_boxes else np.empty((0, 4), np.float32),
        "confs": np.asarray(all_confs, dtype=np.float32),
        "cls": np.asarray(all_cls, dtype=np.float32),
        "masks": compact_masks,
        "tiles": all_tiles,
    }
    return detections, len(tiles)


def finalize_tiled(detections: dict, cfg: dict) -> _SimpleResult:
    """NMS medzi dlaždicami a zloženie masiek do snímky.

    Oddelené od samotnej inferencie, aby sa varianty NMS / zjednotenia masiek dali
    skúšať na uložených detekciách dlaždíc bez opakovaného behu modelu
    (tools/sweep_yolo26_postprocess.py).
    """
    height, width = detections["shape"]
    if detections["boxes"].shape[0] == 0:
        return _empty_result(height, width)
    boxes = detections["boxes"].astype(np.float32, copy=True)
    confs = detections["confs"].astype(np.float32, copy=True)
    cls_array = detections["cls"].astype(np.float32, copy=True)
    compact_masks = list(detections["masks"])
    max_det = int(cfg.get("max_det", 300))

    nms_iou = float(cfg.get("tile_nms_iou", 0.55))
    keep = _nms(boxes, confs, nms_iou)
    if bool(cfg.get("tile_mask_union", False)) and keep.size < boxes.shape[0]:
        boxes, compact_masks = _union_suppressed_masks(
            boxes, confs, compact_masks, keep, nms_iou,
            float(cfg.get("tile_mask_union_min_containment", 0.5)),
            tiles=detections.get("tiles"),
            image_shape=(height, width),
            beyond_tile_only=bool(cfg.get("tile_mask_union_beyond_tile_only", False)),
            edge_band_px=int(cfg.get("tile_mask_union_edge_band_px", 4)),
        )
    boxes = boxes[keep]
    confs = confs[keep]
    cls_array = cls_array[keep]
    compact_masks = [compact_masks[int(k)] for k in keep]

    if boxes.shape[0] > max_det:
        order = np.argsort(confs)[::-1][:max_det]
        boxes = boxes[order]
        confs = confs[order]
        cls_array = cls_array[order]
        compact_masks = [compact_masks[int(k)] for k in order]

    # Expand compact masks → full frame only for surviving instances
    full_masks = np.zeros((len(compact_masks), height, width), dtype=bool)
    for i, (y, x, crop) in enumerate(compact_masks):
        full_masks[i, y : y + crop.shape[0], x : x + crop.shape[1]] = crop

    return _SimpleResult(_SimpleBoxes(boxes, confs, cls_array), _SimpleMasks(full_masks))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compact_overlap(a: tuple[int, int, np.ndarray], b: tuple[int, int, np.ndarray]) -> int:
    """Počet spoločných pixelov dvoch kompaktných masiek (y, x, výrez) v súradniciach snímky."""
    ay, ax, am = a
    by, bx, bm = b
    y0, x0 = max(ay, by), max(ax, bx)
    y1 = min(ay + am.shape[0], by + bm.shape[0])
    x1 = min(ax + am.shape[1], bx + bm.shape[1])
    if y1 <= y0 or x1 <= x0:
        return 0
    return int(np.count_nonzero(
        am[y0 - ay : y1 - ay, x0 - ax : x1 - ax] & bm[y0 - by : y1 - by, x0 - bx : x1 - bx]
    ))


def _compact_union(a: tuple[int, int, np.ndarray], b: tuple[int, int, np.ndarray]) -> tuple[int, int, np.ndarray]:
    ay, ax, am = a
    by, bx, bm = b
    if bm.size == 0:
        return a
    if am.size == 0:
        return b
    y0, x0 = min(ay, by), min(ax, bx)
    y1 = max(ay + am.shape[0], by + bm.shape[0])
    x1 = max(ax + am.shape[1], bx + bm.shape[1])
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    out[ay - y0 : ay - y0 + am.shape[0], ax - x0 : ax - x0 + am.shape[1]] |= am
    out[by - y0 : by - y0 + bm.shape[0], bx - x0 : bx - x0 + bm.shape[1]] |= bm
    return y0, x0, out


def _union_suppressed_masks(
    boxes: np.ndarray,
    confs: np.ndarray,
    compact_masks: list[tuple[int, int, np.ndarray]],
    keep: np.ndarray,
    nms_iou: float,
    min_containment: float,
    tiles: list[tuple[int, int, int, int]] | None = None,
    image_shape: tuple[int, int] | None = None,
    beyond_tile_only: bool = False,
    edge_band_px: int = 4,
) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray]]]:
    """YOLO26_TILE_MASK_UNION: maska potlačeného duplikátu sa pridá (OR) k víťazovi.

    Ten istý objekt vidia dve susedné dlaždice; jedna ho má celý, druhá prerezaný hranou.
    Bežné NMS ponechá box s vyššou istotou a masku druhého zahodí, aj keď práve tá pokrýva
    časť objektu, ktorú víťaz nevidí. Víťaz = prvý ponechaný (v poradí istoty) s IoU boxov
    nad prahom NMS alebo s obsahom masiek |A∩B| / min(|A|, |B|) aspoň `min_containment`.
    Box víťaza sa rozšíri o box duplikátu, inak by ho orezanie masky na box neskôr odrezalo.

    `beyond_tile_only` (tile_mask_union_beyond_tile_only, 26.10.2026): pridá sa len to, čo
    víťaz vidieť nemohol — pixely duplikátu za vnútornou hranou dlaždice víťaza, a to iba
    vtedy, keď sa maska víťaza tej hrany dotýka (objekt je hranou prerezaný), a iba časť
    súvislá s maskou víťaza. Vo vnútri svojej dlaždice víťaz obraz videl a pixely duplikátu
    odmietol; ich pridanie by bolo len prekrytím dvoch nezávislých odhadov (smietky okolo).
    """
    if beyond_tile_only and (tiles is None or image_shape is None):
        beyond_tile_only = False
    boxes = boxes.copy()
    masks = list(compact_masks)
    kept = [int(k) for k in keep]  # torchvision aj numpy NMS vracajú poradie podľa istoty
    kept_set = set(kept)
    kept_boxes = boxes[kept]
    areas = [int(np.count_nonzero(m[2])) for m in masks]
    for j in np.argsort(confs)[::-1]:
        j = int(j)
        if j in kept_set or areas[j] == 0:
            continue
        ious = _pairwise_iou(boxes[j], kept_boxes)
        winner = None
        for pos, i in enumerate(kept):
            if float(confs[i]) < float(confs[j]):
                break
            if ious[pos] >= nms_iou:
                winner = i
                break
            if ious[pos] > 0.0 and areas[i] > 0:
                inter = _compact_overlap(masks[i], masks[j])
                if inter / float(min(areas[i], areas[j])) >= min_containment:
                    winner = i
                    break
        if winner is None:
            continue
        if beyond_tile_only:
            merged = _union_beyond_tile(masks[winner], masks[j], tiles[winner], image_shape, edge_band_px)
            if merged is None:
                continue
            masks[winner] = merged
            areas[winner] = int(np.count_nonzero(merged[2]))
            my, mx, mm = merged
            rows = np.flatnonzero(mm.any(axis=1))
            cols = np.flatnonzero(mm.any(axis=0))
            boxes[winner, 0] = min(boxes[winner, 0], float(mx + cols[0]))
            boxes[winner, 1] = min(boxes[winner, 1], float(my + rows[0]))
            boxes[winner, 2] = max(boxes[winner, 2], float(mx + cols[-1]))
            boxes[winner, 3] = max(boxes[winner, 3], float(my + rows[-1]))
            continue
        masks[winner] = _compact_union(masks[winner], masks[j])
        areas[winner] = int(np.count_nonzero(masks[winner][2]))
        boxes[winner, 0] = min(boxes[winner, 0], boxes[j, 0])
        boxes[winner, 1] = min(boxes[winner, 1], boxes[j, 1])
        boxes[winner, 2] = max(boxes[winner, 2], boxes[j, 2])
        boxes[winner, 3] = max(boxes[winner, 3], boxes[j, 3])
    return boxes, masks


def _union_beyond_tile(
    winner: tuple[int, int, np.ndarray],
    other: tuple[int, int, np.ndarray],
    tile: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    edge_band_px: int,
) -> tuple[int, int, np.ndarray] | None:
    """Pridá k víťazovi len pixely `other` za prerezanou vnútornou hranou jeho dlaždice.

    Vráti novú kompaktnú masku, alebo None, ak sa nič nepridá.
    """
    ty0, tx0, ty1, tx1 = tile
    height, width = image_shape
    wy, wx, wm = winner
    if wm.size == 0 or other[2].size == 0:
        return None
    band = max(1, int(edge_band_px))
    # Ktorých vnútorných hrán (nie okraja snímky) sa maska víťaza dotýka?
    rows = np.flatnonzero(wm.any(axis=1)) + wy
    cols = np.flatnonzero(wm.any(axis=0)) + wx
    cut_left = tx0 > 0 and cols[0] < tx0 + band
    cut_right = tx1 < width and cols[-1] >= tx1 - band
    cut_top = ty0 > 0 and rows[0] < ty0 + band
    cut_bottom = ty1 < height and rows[-1] >= ty1 - band
    if not (cut_left or cut_right or cut_top or cut_bottom):
        return None
    y0, x0, union = _compact_union(winner, other)
    oy, ox, om = other
    added = np.zeros_like(union)
    added[oy - y0 : oy - y0 + om.shape[0], ox - x0 : ox - x0 + om.shape[1]] = om
    # Súradnice snímky pre každý stĺpec/riadok výrezu
    xs = np.arange(union.shape[1]) + x0
    ys = np.arange(union.shape[0]) + y0
    # Za hranou + pás `band` px pred ňou (maska víťaza končí pár px pred okrajom dlaždice,
    # bez pásu by pridaná časť nebola s víťazom súvislá).
    beyond = np.zeros_like(union)
    if cut_left:
        beyond[:, xs < tx0 + band] = True
    if cut_right:
        beyond[:, xs >= tx1 - band] = True
    if cut_top:
        beyond[ys < ty0 + band, :] = True
    if cut_bottom:
        beyond[ys >= ty1 - band, :] = True
    own = np.zeros_like(union)
    own[wy - y0 : wy - y0 + wm.shape[0], wx - x0 : wx - x0 + wm.shape[1]] = wm
    added &= beyond & ~own
    if not added.any():
        return None
    # Len časť súvislá s maskou víťaza (8-susednosť)
    combined = (own | added).astype(np.uint8)
    _, labels = cv2.connectedComponents(combined, connectivity=8)
    own_labels = np.unique(labels[own])
    own_labels = own_labels[own_labels > 0]
    added &= np.isin(labels, own_labels)
    if not added.any():
        return None
    return y0, x0, own | added


def _build_tile_starts(size: int, tile_size: int, stride: int) -> list[int]:
    if size <= tile_size:
        return [0]
    starts = list(range(0, max(1, size - tile_size + 1), max(1, stride)))
    last = max(0, size - tile_size)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _extract_boxes_data(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes_obj = getattr(result, "boxes", None)
    if boxes_obj is None:
        empty = np.empty((0,), dtype=np.float32)
        return np.empty((0, 4), dtype=np.float32), empty, empty

    def _np(t: Any) -> np.ndarray:
        if hasattr(t, "detach"):
            t = t.detach()
        if hasattr(t, "cpu"):
            t = t.cpu()
        return np.asarray(t, dtype=np.float32)

    return _np(boxes_obj.xyxy), _np(boxes_obj.conf), _np(boxes_obj.cls)


def _extract_mask_data(result: Any, target_shape: tuple[int, int]) -> np.ndarray:
    """Extract bool mask array [N, H, W] at target_shape from a YOLO result."""
    th, tw = target_shape
    masks_obj = getattr(result, "masks", None)
    if masks_obj is None:
        return np.zeros((0, th, tw), dtype=bool)
    data = getattr(masks_obj, "data", None)
    if data is None:
        return np.zeros((0, th, tw), dtype=bool)
    if hasattr(data, "detach"):
        data = data.detach()
    if not hasattr(data, "shape"):
        data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3 or data.shape[0] == 0:
        return np.zeros((0, th, tw), dtype=bool)
    # Binarise before the stack reaches host memory, and never hold a full-size
    # float copy: the float32 stack of one tile is up to 300 x 1280^2 x 4 B = 2 GB,
    # which is what exhausted RAM on dense dumps (TODO.md §4). Same threshold on the
    # same values, so the masks are bit-identical to the previous float path.
    if data.shape[1] == th and data.shape[2] == tw:
        return _to_numpy(data > 0.5).astype(bool, copy=False)
    out = np.zeros((data.shape[0], th, tw), dtype=bool)
    for i in range(data.shape[0]):
        out[i] = cv2.resize(
            _to_numpy(data[i]).astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR
        ) > 0.5
    return out


def _to_numpy(t: Any) -> np.ndarray:
    if hasattr(t, "cpu"):
        t = t.cpu()
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def _wrap_yolo_result(raw_result: Any, image_shape: tuple[int, int]) -> _SimpleResult:
    """Wrap a raw YOLO Results object into _SimpleResult at image_shape."""
    boxes, confs, cls_arr = _extract_boxes_data(raw_result)
    masks = _extract_mask_data(raw_result, image_shape)
    n = min(boxes.shape[0], masks.shape[0])
    return _SimpleResult(
        _SimpleBoxes(boxes[:n], confs[:n], cls_arr[:n]),
        _SimpleMasks(masks[:n]),
    )


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Return keep indices. Uses torchvision NMS when available."""
    if boxes.size == 0:
        return np.empty(0, dtype=np.int64)
    if _HAS_TV_NMS and torch is not None:
        try:
            keep = _tv_nms(
                torch.from_numpy(boxes).float(),
                torch.from_numpy(scores).float(),
                iou_threshold,
            )
            return keep.cpu().numpy().astype(np.int64)
        except Exception:
            pass
    return _nms_numpy(boxes, scores, iou_threshold)


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _pairwise_iou(boxes[i], boxes[rest])
        order = rest[ious < iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _pairwise_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    if others.size == 0:
        return np.empty(0, dtype=np.float32)
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    other_areas = (
        np.maximum(0.0, others[:, 2] - others[:, 0])
        * np.maximum(0.0, others[:, 3] - others[:, 1])
    )
    union = np.maximum(box_area + other_areas - inter, 1e-9)
    return (inter / union).astype(np.float32)


def _remap_to_shape(
    result: _SimpleResult,
    scale: float,
    target_shape: tuple[int, int],
) -> _SimpleResult:
    if scale == 1.0:
        return result
    target_h, target_w = target_shape
    boxes = result.boxes.xyxy.astype(np.float32) / scale
    mask_data = result.masks.data
    if mask_data.shape[0] == 0:
        return _SimpleResult(
            _SimpleBoxes(boxes, result.boxes.conf, result.boxes.cls),
            _SimpleMasks(np.zeros((0, target_h, target_w), dtype=bool)),
        )
    remapped = np.zeros((mask_data.shape[0], target_h, target_w), dtype=bool)
    for i, mask in enumerate(mask_data):
        remapped[i] = cv2.resize(
            mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    return _SimpleResult(
        _SimpleBoxes(boxes, result.boxes.conf, result.boxes.cls),
        _SimpleMasks(remapped),
    )


def _empty_result(height: int, width: int) -> _SimpleResult:
    empty = np.empty((0,), dtype=np.float32)
    return _SimpleResult(
        _SimpleBoxes(np.empty((0, 4), dtype=np.float32), empty, empty),
        _SimpleMasks(np.zeros((0, height, width), dtype=bool)),
    )
