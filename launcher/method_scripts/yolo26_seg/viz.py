"""Visualization helpers: mask overlay, diff preview, composite preview panel."""
from __future__ import annotations

import cv2
import numpy as np

try:
    from ...utils.viz_utils import annotate_panel, blend_with_alpha, pad_to_size, resize_if_too_large
except ImportError:
    from utils.viz_utils import annotate_panel, blend_with_alpha, pad_to_size, resize_if_too_large


def extract_mask_array(result, image_shape: tuple[int, int]) -> np.ndarray:
    """Return bool mask array [N, H, W] from a _SimpleResult or raw YOLO result."""
    h, w = image_shape
    masks_obj = getattr(result, "masks", None)
    if masks_obj is None:
        return np.zeros((0, h, w), dtype=bool)
    data = getattr(masks_obj, "data", None)
    if data is None:
        return np.zeros((0, h, w), dtype=bool)
    # Already a bool numpy array (from our _SimpleMasks)
    if isinstance(data, np.ndarray) and data.dtype == bool:
        if data.ndim == 3 and (data.shape[0] == 0 or (data.shape[1] == h and data.shape[2] == w)):
            return data
    # Tensor or float array from raw YOLO result
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[0] == 0:
        return np.zeros((0, h, w), dtype=bool)
    if arr.shape[1] != h or arr.shape[2] != w:
        resized = np.zeros((arr.shape[0], h, w), dtype=np.float32)
        for i in range(arr.shape[0]):
            resized[i] = cv2.resize(arr[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        arr = resized
    return (arr > 0.5).astype(bool)


def iter_instance_masks(result, image_shape: tuple[int, int]):
    """Yield instance masks as [H, W] bool, one at a time.

    Memory-safe alternative to `extract_mask_array`: a dense [N, H, W] stack of
    a dense scene is enormous (208 instances at 2448x3264 = 1.55 GiB, and the
    float32 resize path costs 4x that). Here peak usage is a single mask, and
    masks stored at a reduced working resolution are upscaled on demand.
    """
    h, w = image_shape[:2]
    masks_obj = getattr(result, "masks", None)
    data = getattr(masks_obj, "data", None) if masks_obj is not None else None
    if data is None:
        return
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[0] == 0:
        return
    for i in range(arr.shape[0]):
        mask = arr[i]
        if mask.dtype != bool:
            mask = mask > 0.5
        if mask.shape[0] != h or mask.shape[1] != w:
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        yield mask


def build_mask_canvas_and_union(image_shape: tuple, result) -> tuple[np.ndarray, int, int]:
    """One pass over the instances → (colored canvas, union area px, instance count)."""
    height, width = image_shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    union = np.zeros((height, width), dtype=bool)
    count = 0
    for index, mask in enumerate(iter_instance_masks(result, (height, width))):
        canvas[mask] = _palette_color(index)
        union |= mask
        count += 1
    return canvas, int(np.count_nonzero(union)), count


def build_mask_canvas(image_shape: tuple, mask_array: np.ndarray) -> np.ndarray:
    height, width = image_shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for i, mask in enumerate(mask_array):
        canvas[mask] = _palette_color(i)
    return canvas


def _palette_color(index: int) -> np.ndarray:
    return np.array(
        [(index * 53) % 255, (index * 97 + 80) % 255, (index * 193 + 40) % 255],
        dtype=np.uint8,
    )


def build_overlay(result, image: np.ndarray, mask_canvas: np.ndarray, cfg: dict) -> np.ndarray:
    base = image.copy()
    if mask_canvas.size == 0 or not np.any(mask_canvas):
        return base
    return blend_with_alpha(base, mask_canvas, float(cfg["mask_alpha"]))


def build_diff_preview(before_img: np.ndarray, after_img: np.ndarray, cfg: dict) -> np.ndarray:
    if before_img.shape[:2] != after_img.shape[:2]:
        before_img = cv2.resize(
            before_img, (after_img.shape[1], after_img.shape[0]), interpolation=cv2.INTER_AREA
        )
    diff = cv2.absdiff(before_img, after_img)
    heatmap = cv2.applyColorMap(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), int(cfg["colormap"]))
    return blend_with_alpha(after_img, heatmap, 0.45)


def compose_preview(
    before_img: np.ndarray,
    after_img: np.ndarray,
    before_overlay: np.ndarray,
    after_overlay: np.ndarray,
    diff_preview: np.ndarray,
    has_any_detections: bool,
    cfg: dict,
) -> np.ndarray:
    cell_w = max(1, int(cfg["preview_max_width"]) // 2)
    cell_h = max(1, int(cfg["preview_max_height"]) // 2)
    panels = [
        annotate_panel(resize_if_too_large(before_img, cell_w, cell_h), "Before"),
        annotate_panel(resize_if_too_large(after_img, cell_w, cell_h), "After"),
        annotate_panel(resize_if_too_large(before_overlay, cell_w, cell_h), "Before overlay"),
        annotate_panel(resize_if_too_large(after_overlay, cell_w, cell_h), "After overlay"),
    ]
    if not has_any_detections:
        fallback = annotate_panel(
            resize_if_too_large(diff_preview, cell_w, cell_h), "Diff fallback"
        )
        panels[2] = annotate_panel(resize_if_too_large(fallback, cell_w, cell_h), "No masks detected")
        panels[3] = annotate_panel(resize_if_too_large(fallback, cell_w, cell_h), "No masks detected")
    panels = [pad_to_size(p, cell_w, cell_h) for p in panels]
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    return resize_if_too_large(
        grid,
        max_width=int(cfg["preview_max_width"]),
        max_height=int(cfg["preview_max_height"]),
    )
