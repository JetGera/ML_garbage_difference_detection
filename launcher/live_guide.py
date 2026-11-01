"""Pomôcky pri fotení „po“: obrys predlohy a priebežná rada, ako sa zarovnať.

Obe bežia na serveri, pretože expo-camera v SDK 56 nesprístupňuje snímky náhľadu
a v aplikácii nie je knižnica na spracovanie obrazu:

  * `contour_png` — z fotografie „pred“ vyrobí priehľadný PNG iba s výraznými hranami.
    Aplikácia ho položí nad kameru namiesto polopriehľadnej fotografie; obrys
    neprekrýva to, čo práve vidí kamera.
  * `alignment_hint` — porovná malý snímok z kamery s fotografiou „pred“ (LoFTR, rovnaké
    prahy ako predbežná kontrola) a vráti jednu krátku radu. Aplikácia ho volá
    približne každé dve sekundy, kým je kamera otvorená.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    from .precheck import PRECHECK_CONFIG, _decompose_homography
except ImportError:  # spustenie z priečinka launcher/
    from precheck import PRECHECK_CONFIG, _decompose_homography


# Farba obrysu odpadu (#34D399, akcent aplikácie) v poradí BGR.
LITTER_BGR = (153, 211, 52)


def contour_png(before_path: str | Path, litter_mask: np.ndarray | None = None, out_side: int = 900,
                work_side: int = 400, min_length_ratio: float = 0.14,
                min_straightness: float = 0.45) -> tuple[bytes, int, int] | None:
    """(PNG s priehľadným pozadím, šírka, výška) alebo None, ak sa obrázok nedá načítať.

    Biele čiary sú len orientačné body: obrubník, okraj cesty, stena, stĺp. Tráva a lístie
    dávali pri jednoduchom Cannyho detektore hustú sieť krátkych kľukatých čiar, v ktorej
    sa nedalo zarovnať. Preto:
      * trojnásobný bilaterálny filter a medián na zmenšenine 400 px — vyhladí textúru,
        hrany medzi plochami zachová;
      * ostanú len dlhé (≥ 14 % strany) a zároveň rovné kontúry — rozpätie aspoň 45 %
        polovice ich dĺžky; kľukatý okraj trsu trávy týmto testom neprejde;
      * čiary sa zjednodušia (approxPolyDP) a kreslia vyhladene vo väčšom rozlíšení.
    `litter_mask` (bool, ľubovoľné rozlíšenie toho istého záberu) je odpad nájdený
    detektorom na fotografii „pred“; nakreslí sa zelenou, aby bolo vidno, kam mieriť.
    """
    image = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    work_scale = work_side / max(h, w, 1)
    small = cv2.resize(image, (max(1, int(w * work_scale)), max(1, int(h * work_scale))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    for _ in range(3):
        gray = cv2.bilateralFilter(gray, 9, 50, 7)
    gray = cv2.medianBlur(gray, 7)
    median = float(np.median(gray))
    edges = cv2.Canny(gray, int(0.7 * median), int(min(255, 1.7 * median)))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    keep = []
    for contour in contours:
        length = cv2.arcLength(contour, False)
        if length < min_length_ratio * work_side:
            continue
        _, _, bw, bh = cv2.boundingRect(contour)
        # Otvorená čiara má kontúru „tam a späť“, preto polovica dĺžky.
        if (bw * bw + bh * bh) ** 0.5 / (length / 2) < min_straightness:
            continue
        keep.append(cv2.approxPolyDP(contour, 2.0, False))

    out_scale = min(out_side / max(h, w, 1), 1.0)
    ow, oh = max(1, int(w * out_scale)), max(1, int(h * out_scale))
    factor = ow / small.shape[1]
    alpha = np.zeros((oh, ow), dtype=np.uint8)
    cv2.polylines(alpha, [(c * factor).astype(np.int32) for c in keep], False, 255, 2, lineType=cv2.LINE_AA)

    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[..., :3] = 255  # biela čiara, dobre viditeľná na zelenom aj tmavom pozadí
    rgba[..., 3] = (alpha.astype(np.float32) * 0.85).astype(np.uint8)

    if litter_mask is not None and litter_mask.any():
        mask = cv2.resize(litter_mask.astype(np.uint8) * 255, (ow, oh), interpolation=cv2.INTER_NEAREST)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outlines = [c for c in outlines if cv2.contourArea(c) > 80]
        layer = np.zeros((oh, ow), dtype=np.uint8)
        cv2.drawContours(layer, outlines, -1, 255, 4, lineType=cv2.LINE_AA)
        on = layer > 0
        rgba[on, 0], rgba[on, 1], rgba[on, 2] = LITTER_BGR
        rgba[on, 3] = layer[on]

    ok, buffer = cv2.imencode(".png", rgba)
    if not ok:
        return None
    return buffer.tobytes(), ow, oh


def litter_mask(yolo_runner, image_path: str | Path) -> np.ndarray | None:
    """Zjednotenie masiek odpadu z detektora pre jednu fotografiu (bool), alebo None.

    Ten istý priechod ako `inspect_image` (kontrola fotky „pred“), len vráti aj masku.
    Pri chybe None — obrys sa vtedy pošle bez zvýraznenia odpadu.
    """
    try:
        from .method_scripts.yolo26_seg.config import get_effective_config
        from .method_scripts.yolo26_seg.postprocess import InstancePostprocessor
        from .method_scripts.yolo26_seg.viz import iter_instance_masks
    except ImportError:
        from method_scripts.yolo26_seg.config import get_effective_config
        from method_scripts.yolo26_seg.postprocess import InstancePostprocessor
        from method_scripts.yolo26_seg.viz import iter_instance_masks
    try:
        image = yolo_runner._read_color_image(Path(image_path))
        model = yolo_runner._load_model()
        cfg = get_effective_config(yolo_runner.inference_profile)
        result, _, _ = yolo_runner._run_predict(
            model, image, yolo_runner._resolve_device(), yolo_runner._resolve_class_ids(model), cfg,
            InstancePostprocessor(cfg),
        )
        union = np.zeros(image.shape[:2], dtype=bool)
        for mask in iter_instance_masks(result, image.shape[:2]):
            union |= mask
        return union
    except Exception:  # noqa: BLE001 — zvýraznenie je doplnok, obrys musí prísť aj bez neho
        return None


def alignment_hint(before_path: str | Path, frame_path: str | Path, matcher, cfg: dict | None = None) -> dict:
    """Jedna rada pre používateľa a čísla, z ktorých vznikla."""
    c = {**PRECHECK_CONFIG, **(cfg or {})}
    if matcher is None or not getattr(matcher, "available", True):
        return {"state": "unavailable", "message": ""}

    scene = matcher.match(before_path, frame_path)
    if getattr(scene, "failed", False) or not scene.available:
        return {"state": "unavailable", "message": ""}
    overlap = float(scene.overlap_ratio)
    if not scene.same_scene:
        return {"state": "lost", "overlap": overlap,
                "message": "Miesto z prvej fotografie zatiaľ nevidno – namierte telefón podľa predlohy."}

    result = {"state": "adjust", "overlap": overlap}
    if scene.homography is not None:
        geometry = _decompose_homography(scene.homography)
        result.update({"scale": geometry["scale"], "rotation": geometry["rotation_deg"]})
        scale, rotation = geometry["scale"], geometry["rotation_deg"]
        if scale and scale < float(c["min_scale"]):
            return {**result, "message": "Stojíte bližšie ako pri prvej fotografii – odstúpte kúsok dozadu."}
        if scale > float(c["max_scale"]):
            return {**result, "message": "Stojíte ďalej ako pri prvej fotografii – podíďte bližšie."}
        if abs(rotation) > float(c["warn_rotation_deg"]):
            return {**result, "message": f"Telefón je natočený o {abs(rotation):.0f}° – vyrovnajte ho podľa predlohy."}
    if overlap < float(c["warn_overlap"]):
        return {**result, "message": "Záber sedí len čiastočne – posuňte telefón tak, aby sa kryl s predlohou."}
    return {**result, "state": "ok", "message": "Záber sedí, môžete fotiť."}
