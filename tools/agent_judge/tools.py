"""Nástroje agenta nad balíkom páru (`results/agent/bundles/<id>/`).

Dve rodiny — presne to, čo ablácia oddeľuje:
  VISION   všeobecné zrakové pomôcky: priblíženie výrezu a geometrické zarovnanie páru.
           Nepoužívajú nič, čo sme učili na odpade (LoFTR je všeobecný matcher).
  HYBRID   súčasti hybridu: zhoda miesta, detektor odpadu (model foldu, ktorý scénu
           nevidel), viditeľnosť odpadu v zábere „po“, anti-tamper, klasifikátory špiny.

Popisy hovoria, ČO číslo meria a ktorým smerom je podozrivé — nie prahy hybridu ani
jeho verdikt (`fuse()` agent nevidí). Výstup nástroja je text (JSON) + obrázky.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .split import PROJEKT

BUNDLES = PROJEKT / "results" / "agent" / "bundles"
ZOOM_MAX_SIDE = 1280
ZOOM_MIN_FRACTION = 0.05
# P40i (10.11.2026): balík má fotky zmenšené na 1536 px, model ich dostane na 1280 px a zoom
# vyrezával z 1536 px — ohorky na pár metrov tak mali ~5 px. Voliteľne (predvolene vypnuté,
# správanie P40–P40h sa nemení): zoom z originálu a mriežka dlaždíc z originálu k úvodu páru.
HIRES = {"zoom_original": False, "tiles": 0}


@dataclass
class ToolResult:
    text: str
    images: list[tuple[str, Path | Image.Image]] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    family: str          # "vision" | "hybrid"
    description: str
    args: dict           # názov → popis
    fn: object

    def spec(self) -> str:
        args = ", ".join(f'"{k}": {v}' for k, v in self.args.items()) or "none"
        return f"- {self.name}: {self.description}\n  args: {{{args}}}"


class Bundle:
    def __init__(self, pair_id: str, root: Path = BUNDLES) -> None:
        self.dir = root / pair_id
        self.data = json.loads((self.dir / "bundle.json").read_text(encoding="utf-8"))
        self.signals = self.data["signals_cv"]

    def image(self, name: str) -> Path | None:
        path = self.dir / f"{name}.jpg"
        return path if path.exists() else None

    def original(self, name: str) -> Image.Image | None:
        """Pôvodná fotografia (before/after) v plnom rozlíšení s EXIF orientáciou ako v balíku.
        None, ak chýba alebo nesedí pomer strán s obrázkom balíka (vtedy zlomky výrezu nesedia)."""
        cache = self.__dict__.setdefault("_orig", {})
        if name in cache:
            return cache[name]
        from PIL import ImageOps
        out = None
        raw = self.data.get(name)
        if raw and self.image(name) is not None:
            path = Path(raw)
            if not path.exists() and "/dp/" in raw:  # cesta z klastra → lokálny koreň
                path = PROJEKT.parent / raw.split("/dp/", 1)[1]
            if path.exists():
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                bw, bh = Image.open(self.image(name)).size
                if abs(img.width / img.height - bw / bh) < 0.01 and max(img.size) > max(bw, bh):
                    out = img
        cache[name] = out
        return out


def tiles(bundle: Bundle, name: str, n: int) -> list[tuple[str, Image.Image]]:
    """n×n dlaždíc z originálu (bez prekryvu), popis s polohou v zlomkoch obrázka."""
    img = bundle.original(name)
    if img is None and bundle.image(name) is not None:  # originál nie je väčší → obrázok balíka
        img = Image.open(bundle.image(name)).convert("RGB")
    if img is None or n < 2:
        return []
    out = []
    for r in range(n):
        for c in range(n):
            box = (c / n, r / n, (c + 1) / n, (r + 1) / n)
            crop = img.crop((round(box[0] * img.width), round(box[1] * img.height),
                             round(box[2] * img.width), round(box[3] * img.height)))
            out.append((f"{name.upper()} tile row {r + 1}/{n}, column {c + 1}/{n} "
                        f"[{box[0]:.2f}, {box[1]:.2f}, {box[2]:.2f}, {box[3]:.2f}]", crop))
    return out


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------- VISION

def zoom(bundle: Bundle, image: str = "after", box=None, **_) -> ToolResult:
    allowed = {"before": "before", "after": "after", "aligned_after": "aligned_after"}
    if image not in allowed or bundle.image(allowed[image]) is None:
        return ToolResult(f'error: image must be one of {sorted(k for k in allowed if bundle.image(k))}')
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except Exception:
        return ToolResult('error: box must be [x0, y0, x1, y1] with fractions 0..1 of width/height')
    x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
    y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
    if x1 - x0 < ZOOM_MIN_FRACTION or y1 - y0 < ZOOM_MIN_FRACTION:
        return ToolResult(f"error: box too small (min {ZOOM_MIN_FRACTION} of width and height)")
    src = (bundle.original(image) if HIRES["zoom_original"] and image in ("before", "after") else None) \
        or Image.open(bundle.image(allowed[image]))
    w, h = src.size
    crop = src.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    scale = ZOOM_MAX_SIDE / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    box_txt = f"[{x0:.2f}, {y0:.2f}, {x1:.2f}, {y1:.2f}]"
    return ToolResult(json.dumps({"image": image, "box": box_txt}), [(f"zoom of {image} {box_txt}", crop)])


def aligned_view(bundle: Bundle, **_) -> ToolResult:
    geo = bundle.data["geometry"]
    if not geo.get("aligned"):
        return ToolResult(json.dumps({
            "aligned": False,
            "note": "The two photos could not be geometrically registered (no consistent "
                    "perspective mapping found). This happens for different places, but also for "
                    "the same place shot from a very different position or with little texture."}))
    return ToolResult(json.dumps({
        "aligned": True,
        "after_frame_share_of_before": geo["after_frame_share_of_before"],
        "note": "Image 1: the AFTER photo warped into the BEFORE photo's viewpoint (black = not "
                "covered by AFTER). Image 2: the BEFORE photo with the AFTER photo's field of view "
                "outlined in green; darkened parts of BEFORE are NOT visible in AFTER. "
                "after_frame_share_of_before = fraction of the BEFORE frame that AFTER shows."}),
        [("AFTER warped onto BEFORE", bundle.image("aligned_after")),
         ("BEFORE with AFTER field of view (green)", bundle.image("frame_outline"))])


# ---------------------------------------------------------------- HYBRID

def scene_match(bundle: Bundle, **_) -> ToolResult:
    s = bundle.signals
    return ToolResult(json.dumps({
        "same_scene": bool(s.get("same_scene")), "inliers": s.get("scene_inliers"),
        "overlap": _r(s.get("overlap")),
        "note": "Feature matching (LoFTR, SIFT as fallback). inliers = matched points consistent "
                "with one perspective mapping; hundreds or more is strong evidence of the same place, "
                "a few dozen is weak. overlap = fraction of the BEFORE frame covered by AFTER."}))


def litter_detector(bundle: Bundle, **_) -> ToolResult:
    d = bundle.data["detector"]
    return ToolResult(json.dumps({
        "before": {"objects": d["before_instances"], "area_fraction": _r(d["before_mask_area_ratio"], 4),
                   "mean_confidence": _r(d["before_mean_confidence"])},
        "after": {"objects": d["after_instances"], "area_fraction": _r(d["after_mask_area_ratio"], 4),
                  "mean_confidence": _r(d["after_mean_confidence"])},
        "note": "Litter segmentation model (YOLO, trained on litter; this model never saw this "
                "scene). area_fraction = share of the image covered by detected litter. It can miss "
                "litter (especially small or camouflaged items) and can mistake natural objects for "
                "litter. Images: detections drawn on BEFORE and AFTER."}),
        [("BEFORE with detected litter", bundle.image("before_detections")),
         ("AFTER with detected litter", bundle.image("after_detections"))])


def litter_visibility(bundle: Bundle, **_) -> ToolResult:
    fov = bundle.signals.get("fov_coverage")
    images = []
    if bundle.image("litter_in_frame") is not None:
        images.append(("BEFORE: detected litter (red) and AFTER field of view (green)",
                       bundle.image("litter_in_frame")))
    return ToolResult(json.dumps({
        "litter_area_visible_in_after": _r(fov),
        "note": "Fraction of the litter detected in BEFORE that lies inside the AFTER photo's field "
                "of view (after geometric registration). Low values mean the AFTER photo does not show "
                "where most of the litter was (it may have been framed out rather than removed). "
                "null = registration or detection unavailable."}), images)


def tamper_check(bundle: Bundle, **_) -> ToolResult:
    s = bundle.signals
    return ToolResult(json.dumps({
        "flat_fill": _r(s.get("flat_fill")), "copy_move_group": bundle.data.get("copymove_group"),
        "note": "flat_fill = fraction of the changed region that is unnaturally uniform in AFTER "
                "(real ground has texture; solid paint-over is flat), 0..1, higher = more suspicious. "
                "copy_move_group = largest set of matching keypoints repeated with one shift inside the "
                "former litter area of AFTER (cloned patches); phone photos usually give 0-1. "
                "Neither detects realistic AI inpainting."}))


def dirt_classifiers(bundle: Bundle, **_) -> ToolResult:
    s = bundle.signals
    return ToolResult(json.dumps({
        "efficientnet_dirty_drop": _r(s.get("dirty_signed")),
        "clip_littered_drop": _r(s.get("clip_signed")),
        "detected_litter_area_removed": _r(s.get("yolo_area_removal")),
        "note": "Whole-image classifiers. efficientnet_dirty_drop = P(dirty) BEFORE minus P(dirty) "
                "AFTER from a classifier trained on litter crops; clip_littered_drop = same with CLIP "
                "zero-shot 'littered'. Positive = AFTER looks cleaner. detected_litter_area_removed = "
                "relative drop of detected litter area (1 = none detected in AFTER)."}))


TOOLS = {t.name: t for t in [
    Tool("zoom", "vision", "Crop a region of an image and return it enlarged.",
         {"image": '"before" | "after" | "aligned_after"',
          "box": "[x0, y0, x1, y1] fractions 0..1 of width/height"}, zoom),
    Tool("aligned_view", "vision",
         "Register AFTER onto BEFORE geometrically; shows the warped AFTER and which part of BEFORE "
         "the AFTER photo covers.", {}, aligned_view),
    Tool("scene_match", "hybrid", "Keypoint-matching test whether both photos show the same place.",
         {}, scene_match),
    Tool("litter_detector", "hybrid", "Run the litter segmentation model on BEFORE and AFTER.",
         {}, litter_detector),
    Tool("litter_visibility", "hybrid",
         "Measure how much of the BEFORE litter lies inside the AFTER photo's field of view.",
         {}, litter_visibility),
    Tool("tamper_check", "hybrid", "Image-forensics checks on AFTER (paint-over, cloned patches).",
         {}, tamper_check),
    Tool("dirt_classifiers", "hybrid", "Whole-image 'how dirty' classifiers, BEFORE vs AFTER.",
         {}, dirt_classifiers),
]}

VISION = [n for n, t in TOOLS.items() if t.family == "vision"]
HYBRID = [n for n, t in TOOLS.items() if t.family == "hybrid"]


def run_tool(bundle: Bundle, name: str, args: dict | None) -> ToolResult:
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult(f"error: unknown tool {name!r}")
    try:
        return tool.fn(bundle, **(args or {}))
    except TypeError as exc:
        return ToolResult(f"error: bad arguments for {name}: {exc}")
