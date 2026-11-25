"""Váha odstráneného odpadu podľa typu kusu (02.11.2026).

Body za množstvo (backend/cleanupPoints.js) rátajú odstránené kusy. Ohorok tak vážil ako
fľaša. Tu sa každý kus z fotografie pred upratovaním zaradí do skupiny drobný / bežný / veľký
klasifikátorom nad vlastnosťami SigLIP2 SO400M (tools/litter_type_train.py). Drobný kus,
o ktorom je klasifikátor istý aspoň na 0,85, váži 0,25, ostatné 1. Pri tomto prahu bol na
vlastných scénach v krížovej validácii odhad „drobný“ správny v 98,8 % prípadov, takže
poctivé upratovanie bežných predmetov body takmer nestratí.

Kusy sa čítajú z obrázka masiek detektora (before_masks.png), kde má každý kus vlastnú farbu.
Keď váhy klasifikátora chýbajú alebo zlyhá výpočet, vráti None a body sa rátajú ako predtým.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PROBE_PATH = Path(__file__).resolve().parents[1] / "weights" / "litter_type_siglip2.joblib"
TINY_THRESHOLD = float(os.getenv("LITTER_TYPE_TINY_THRESHOLD", "0.85"))
TINY_WEIGHT = float(os.getenv("LITTER_TYPE_TINY_WEIGHT", "0.25"))
MARGIN, CONTEXT, MIN_SIDE, MIN_PIXELS = 0.15, 2.5, 24, 50
# Na hustej skládke má detektor aj stovky kusov; priemerná váha sa odhadne z najväčších,
# aby klasifikácia nepredĺžila analýzu.
MAX_PIECES = int(os.getenv("LITTER_TYPE_MAX_PIECES", "40"))


@lru_cache(maxsize=1)
def _model():
    if os.getenv("LITTER_TYPE_ENABLED", "1") != "1" or not PROBE_PATH.exists():
        return None
    import joblib
    import open_clip
    import torch

    bundle = joblib.load(PROBE_PATH)
    name, pretrained = bundle["clip"].split("/")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
    # Polovičná presnosť: model zaberá ~0,9 GB namiesto ~1,7 GB. V plnej presnosti sa na
    # karte s 8 GB vedľa modelov hodnotenia nezmestil a analýza dvojice trvala 10-krát dlhšie.
    model = model.half() if device == "cuda" else model
    model.eval()
    return model, preprocess, bundle, device


def _instances(mask_canvas: np.ndarray):
    """Masky jednotlivých kusov: každá farba (okrem čiernej) je jeden kus."""
    flat = mask_canvas.reshape(-1, mask_canvas.shape[-1])
    colors = np.unique(flat[np.any(flat != 0, axis=1)], axis=0)
    for color in colors:
        mask = np.all(mask_canvas == color, axis=-1)
        if int(mask.sum()) >= MIN_PIXELS:
            yield mask


def _views(image, mask):
    from PIL import Image

    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x2 - x1, y2 - y1
    if min(w, h) < MIN_SIDE:
        return None
    H, W = mask.shape
    bx1, by1 = int(max(0, x1 - MARGIN * w)), int(max(0, y1 - MARGIN * h))
    bx2, by2 = int(min(W, x2 + MARGIN * w)), int(min(H, y2 + MARGIN * h))
    tight = image[by1:by2, bx1:bx2].copy()
    masked = tight.copy()
    masked[~mask[by1:by2, bx1:bx2]] = 127
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h) * CONTEXT
    context = image[int(max(0, cy - side / 2)):int(min(H, cy + side / 2)), int(max(0, cx - side / 2)):int(min(W, cx + side / 2))]
    return [Image.fromarray(v[:, :, ::-1]) for v in (tight, masked, context)]


def removed_weight(before_path, before_masks_path, removed: int, before_count: int) -> dict | None:
    """Vážený počet odstránených kusov: odstránené × priemerná váha kusov na fotografii pred."""
    if removed <= 0 or before_count <= 0:
        return {"weight": 0.0, "tiny": 0, "pieces": 0}
    loaded = _model()
    if loaded is None:
        return None
    try:
        import cv2
        import torch

        model, preprocess, bundle, device = loaded
        image = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
        canvas = cv2.imread(str(before_masks_path), cv2.IMREAD_COLOR)
        if image is None or canvas is None:
            return None
        if canvas.shape[:2] != image.shape[:2]:
            canvas = cv2.resize(canvas, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        masks = sorted(_instances(canvas), key=lambda m: -int(m.sum()))[:MAX_PIECES]
        pieces = [v for v in (_views(image, m) for m in masks) if v is not None]
        if not pieces:
            return None
        feats = []
        for view in range(3):
            batch = torch.stack([preprocess(p[view]) for p in pieces]).to(device)
            if device == "cuda":
                batch = batch.half()
            with torch.no_grad():
                f = model.encode_image(batch).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        probe = bundle["probe"]
        p_tiny = probe.predict_proba(np.concatenate(feats, axis=1))[:, list(probe.classes_).index("drobny")]
        weights = np.where(p_tiny >= TINY_THRESHOLD, TINY_WEIGHT, 1.0)
        return {
            "weight": round(float(removed * weights.mean()), 3),
            "tiny": int((p_tiny >= TINY_THRESHOLD).sum()),
            "pieces": len(pieces),
        }
    except Exception as exc:  # noqa: BLE001 — váhy sú doplnok, analýzu nesmú zhodiť
        logger.warning("Litter type weighting failed: %s", exc)
        return None
