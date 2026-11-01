"""Anonymizácia fotografií pred zverejnením: rozmazanie ľudí a evidenčných čísel vozidiel.

Prečo. Fotografie upratovaní zverejnené na mape a fotografie nahlásených skládok vidia aj
iní používatelia, spolu s miestom a časom. Človeka v takej situácii spoznať aj bez tváre
(postava, oblečenie, auto), preto sa rozmazáva celá postava, nie len tvár. Detektory tvárí
navyše nevidia ľudí otočených chrbtom; maska postavy z modelu COCO áno.

Čo sa rozmazáva.
  * Ľudia: maska inštančnej segmentácie triedy `person` (COCO), rozšírená o pevný pás
    0,35 % dlhšej strany (okraj postavy, ktorý maska minie) a za ním úzky mäkký prechod
    (~0,25 %), aby rozmazanie nekončilo ostrou hranou.
  * Evidenčné čísla, dve metódy na porovnanie (tools/eval_plate_blur.py):
      - `crude`  — spodných PLATE_CRUDE_FRACTION rámčeka každého vozidla (auto, motorka,
                   autobus, nákladné auto); netreba ďalší model, rozmaže aj časť karosérie.
      - `model`  — rámčeky detektora evidenčných čísel (ANONYMIZE_PLATE_WEIGHTS) s okrajom;
                   ak váhy chýbajú, použije sa `crude`.
      - `both`   — zjednotenie oboch (predvolené).

Rozmazanie: pixelizácia blokmi (~1/60 dlhšej strany) a Gaussov filter. Samotný Gauss sa dá
pri malom polomere čiastočne vrátiť; pixelizácia informáciu zahodí.

Originály sa tu nemenia. Používajú sa len kópie, ktoré vidí niekto iný ako vlastník.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Dva priechody modelmi COCO, výsledky sa zjednotia. Model x pri 1920 px nájde viac ľudí
# v skupine (scéna 44: 10 z 10, model m pri 1280 px 7 z 10 a nohy čiastočne zakrytej osoby
# ostali ostré), m pri 1280 px zas viac vozidiel na snímkach áut zblízka (Open Images).
# Pri zverejnení je chýbajúce rozmazanie horšie ako zbytočné, preto oba. Formát
# ANONYMIZE_COCO_PASSES: „váhy:vstup,váhy:vstup“.
DEFAULT_COCO_PASSES = "yolo26x-seg.pt:1920,yolo26m-seg.pt:1280"
# Detektor čísel morsetechlab/yolov11-license-plate-detection (AGPL-3.0), veľkosť n.
# Porovnanie na 200 snímkach Open Images (tools/eval_plate_blur.py, AI/experiments.md):
# crude zakryje 31 % čísel, model 82 %, oba spolu 88 % (s filtrom veľkých nálezov, čísla do 15 %
# šírky snímky 81 % / 89 % ako bez filtra) — predvolené je preto `both`.
DEFAULT_PLATE_WEIGHTS = PROJECT_ROOT / "weights" / "plates" / "license-plate-finetune-v1n.pt"

PERSON = 0
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PLATE_MODES = {"crude", "model", "both"}

COCO_CONF = float(os.environ.get("ANONYMIZE_CONF", "0.25"))
PLATE_CONF = float(os.environ.get("ANONYMIZE_PLATE_CONF", "0.25"))
PLATE_IMGSZ = int(os.environ.get("ANONYMIZE_PLATE_IMGSZ", "1280"))
FALLBACK_IMGSZ = 1280
# Pevný pás okolo masky postavy a za ním mäkký prechod rovnakej šírky, oboje ako podiel
# dlhšej strany (0,0035 ≈ 14 px pri 12 Mpx). Pôvodne bol pás ~1 % bez prechodu.
PERSON_MARGIN = float(os.environ.get("ANONYMIZE_PERSON_MARGIN", "0.0035"))
PLATE_CRUDE_FRACTION = float(os.environ.get("ANONYMIZE_PLATE_CRUDE_FRACTION", "0.4"))
PLATE_PAD = float(os.environ.get("ANONYMIZE_PLATE_PAD", "0.15"))
# Veľké „číslo“ (širšie ako tento podiel šírky snímky) sa prijme len vnútri nájdeného vozidla.
# Číslo takej veľkosti by bolo len na zábere auta zblízka, aký pri upratovaní nevzniká;
# bez tejto podmienky detektor označil za číslo pás obrubníka cez tretinu snímky (scéna 44).
PLATE_MAX_FREE_WIDTH = float(os.environ.get("ANONYMIZE_PLATE_MAX_FREE_WIDTH", "0.25"))
PLATE_IN_VEHICLE = 0.5


@dataclass
class AnonymizeResult:
    image: np.ndarray
    region: np.ndarray  # bool HxW: čo sa rozmazalo
    persons: int = 0
    vehicles: int = 0
    plates: int = 0
    plate_method: str = "crude"
    boxes: dict = field(default_factory=dict)

    def info(self) -> dict:
        h, w = self.region.shape
        return {
            "persons": self.persons,
            "vehicles": self.vehicles,
            "plates": self.plates,
            "plateMethod": self.plate_method,
            "blurredFraction": round(float(self.region.mean()), 4) if h and w else 0.0,
        }


def _resolve_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch je v prostredí vždy
        return "cpu"


def blur_region(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Pixelizácia + Gauss vnútri `region` (bool HxW). Vracia novú snímku."""
    if not region.any():
        return image.copy()
    h, w = region.shape
    block = max(8, max(h, w) // 60)
    small = cv2.resize(image, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = block * 2 + 1
    blurred = cv2.GaussianBlur(pixelated, (k, k), 0)
    out = image.copy()
    out[region] = blurred[region]
    return out


def blur_with_alpha(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Rozmazanie s mäkkým okrajom: `alpha` (float HxW, 0–1) je podiel rozmazanej snímky."""
    ys, xs = np.nonzero(alpha > 0)
    if not len(ys):
        return image.copy()
    h, w = alpha.shape
    # Počíta sa len vo výreze okolo rozmazaných oblastí (12 Mpx celé by trvalo ~1–2 s);
    # veľkosť blokov pixelizácie sa berie z celej snímky, aby nezávisela od výrezu.
    block = max(8, max(h, w) // 60)
    pad = block * 2
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    small = cv2.resize(crop, (max(1, cw // block), max(1, ch // block)), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (cw, ch), interpolation=cv2.INTER_NEAREST)
    blurred = cv2.GaussianBlur(pixelated, (block * 2 + 1, block * 2 + 1), 0)
    a = alpha[y0:y1, x0:x1, None].astype(np.float32)
    out = image.copy()
    out[y0:y1, x0:x1] = (crop.astype(np.float32) * (1 - a) + blurred.astype(np.float32) * a).round().astype(np.uint8)
    return out


def person_alpha(person_mask: np.ndarray, margin: float = PERSON_MARGIN) -> np.ndarray:
    """Váha rozmazania ľudí: maska a pás `margin` okolo nej = 1, za ním mäkký prechod von.

    Postava je rozmazaná vždy celá; pás zakryje nepresný okraj masky (vlasy, prsty, voľné
    oblečenie, chodidlá), krátky prechod odstráni ostrú hranu „škvrny“.
    """
    if not person_mask.any():
        return np.zeros(person_mask.shape, dtype=np.float32)
    h, w = person_mask.shape
    radius = max(2, int(round(max(h, w) * margin)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    solid = cv2.dilate(person_mask.astype(np.uint8), kernel)
    # Prechod: pevný pás sa zjemní Gaussom so σ = polomer/4, takže váha klesne na nulu
    # asi pol polomeru za pásom; vnútri pevného pásu ostáva 1.
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), sigmaX=max(1.0, radius / 4))
    soft = np.clip(soft * 2, 0, 1)
    return np.maximum(soft, solid.astype(np.float32))


def crude_plate_boxes(vehicle_boxes: list[tuple[float, float, float, float]], fraction: float = PLATE_CRUDE_FRACTION):
    """Spodná časť rámčeka vozidla, kde býva evidenčné číslo (vpredu aj vzadu)."""
    out = []
    for x1, y1, x2, y2 in vehicle_boxes:
        out.append((x1, y2 - (y2 - y1) * fraction, x2, y2))
    return out


def _box_mask(shape: tuple[int, int], boxes, pad: float = 0.0) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        xa, ya = int(max(0, np.floor(x1 - px))), int(max(0, np.floor(y1 - py)))
        xb, yb = int(min(w, np.ceil(x2 + px))), int(min(h, np.ceil(y2 + py)))
        if xb > xa and yb > ya:
            mask[ya:yb, xa:xb] = True
    return mask


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside_fraction(inner, outer) -> float:
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area if area > 0 else 0.0


def plausible_plates(plate_boxes, vehicle_boxes, width: int, max_free_width: float = PLATE_MAX_FREE_WIDTH):
    """Odstráni veľké nálezy detektora čísel, ktoré neležia na žiadnom vozidle."""
    kept = []
    for box in plate_boxes:
        if (box[2] - box[0]) <= max_free_width * width or any(
            _inside_fraction(box, vehicle) >= PLATE_IN_VEHICLE for vehicle in vehicle_boxes
        ):
            kept.append(box)
    return kept


def _dedupe(boxes, threshold: float = 0.5):
    """Rámčeky z viacerých priechodov: ten istý objekt (IoU ≥ 0,5) sa započíta raz."""
    kept = []
    for box in boxes:
        if all(_iou(box, other) < threshold for other in kept):
            kept.append(box)
    return kept


class Anonymizer:
    def __init__(
        self,
        coco_passes: str | None = None,
        plate_weights: str | Path | None = None,
        device: str | None = "auto",
        plates: str | None = None,
    ) -> None:
        spec = coco_passes or os.environ.get("ANONYMIZE_COCO_PASSES") or DEFAULT_COCO_PASSES
        self.coco_passes = []
        for item in spec.split(","):
            name, _, size = item.strip().rpartition(":")
            weights = Path(name)
            if not weights.is_absolute():
                weights = PROJECT_ROOT / weights
            self.coco_passes.append((weights, int(size)))
        plate_env = plate_weights or os.environ.get("ANONYMIZE_PLATE_WEIGHTS") or ""
        if plate_env:
            self.plate_weights = Path(plate_env)
        else:
            self.plate_weights = DEFAULT_PLATE_WEIGHTS if DEFAULT_PLATE_WEIGHTS.is_file() else None
        self.device = _resolve_device(device)
        mode = (plates or os.environ.get("ANONYMIZE_PLATES") or "both").strip().lower()
        self.default_plates = mode if mode in PLATE_MODES else "both"
        self._coco = []
        self._plate_model = None
        self._lock = threading.Lock()

    @property
    def plate_model_available(self) -> bool:
        return self.plate_weights is not None and self.plate_weights.is_file()

    def _ensure(self):
        with self._lock:
            if not self._coco:
                from ultralytics import YOLO

                self._coco = [(YOLO(str(weights), task="segment"), size) for weights, size in self.coco_passes]
            if self._plate_model is None and self.plate_model_available:
                from ultralytics import YOLO

                self._plate_model = YOLO(str(self.plate_weights), task="detect")

    def _predict(self, model, image: np.ndarray, imgsz: int):
        def run(size: int):
            return model.predict(
                image,
                imgsz=size,
                conf=COCO_CONF,
                classes=[PERSON, *VEHICLES],
                retina_masks=True,
                device=self.device,
                verbose=False,
            )[0]

        try:
            return run(imgsz)
        except RuntimeError as error:
            # Pri nedostatku pamäte grafickej karty (iné modely služby) radšej menší vstup
            # ako žiadna anonymizácia — pri zlyhaní by sa fotografia nezverejnila vôbec.
            if "out of memory" not in str(error).lower() or imgsz <= FALLBACK_IMGSZ:
                raise
            import torch

            torch.cuda.empty_cache()
            return run(FALLBACK_IMGSZ)

    def detect(self, image: np.ndarray) -> dict:
        """Ľudia (masky v plnom rozlíšení), vozidlá a čísla (rámčeky v pixeloch), zjednotené z priechodov."""
        self._ensure()
        h, w = image.shape[:2]
        person_mask = np.zeros((h, w), dtype=bool)
        person_boxes, vehicle_boxes = [], []
        for model, imgsz in self._coco:
            result = self._predict(model, image, imgsz)
            if result.boxes is None or not len(result.boxes):
                continue
            classes = result.boxes.cls.cpu().numpy().astype(int)
            xyxy = result.boxes.xyxy.cpu().numpy()
            masks = result.masks.data.cpu().numpy() if result.masks is not None else None
            for index, cls in enumerate(classes):
                box = tuple(float(v) for v in xyxy[index])
                if cls == PERSON:
                    person_boxes.append(box)
                    if masks is not None:
                        m = masks[index]
                        if m.shape != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                        person_mask |= m.astype(bool)
                    else:
                        person_mask |= _box_mask((h, w), [box])
                elif cls in VEHICLES:
                    vehicle_boxes.append(box)
        plate_boxes = []
        if self._plate_model is not None:
            plate_result = self._plate_model.predict(
                image, imgsz=PLATE_IMGSZ, conf=PLATE_CONF, device=self.device, verbose=False
            )[0]
            if plate_result.boxes is not None and len(plate_result.boxes):
                plate_boxes = plausible_plates(
                    [tuple(float(v) for v in box) for box in plate_result.boxes.xyxy.cpu().numpy()],
                    vehicle_boxes,
                    w,
                )
        return {
            "person_mask": person_mask,
            "persons": len(_dedupe(person_boxes)),
            # Na rozmazanie všetky rámčeky (zjednotenie priechodov), na počet bez duplikátov.
            "vehicle_boxes": vehicle_boxes,
            "vehicles": len(_dedupe(vehicle_boxes)),
            "plate_boxes": plate_boxes,
        }

    def anonymize(self, image: np.ndarray, plates: str | None = None) -> AnonymizeResult:
        mode = (plates or self.default_plates).lower()
        if mode not in PLATE_MODES:
            mode = self.default_plates
        if mode in {"model", "both"} and not self.plate_model_available:
            mode = "crude"
        found = self.detect(image)
        h, w = image.shape[:2]

        alpha = person_alpha(found["person_mask"])

        crude = crude_plate_boxes(found["vehicle_boxes"]) if mode in {"crude", "both"} else []
        model = found["plate_boxes"] if mode in {"model", "both"} else []
        plate_region = np.zeros((h, w), dtype=bool)
        if crude:
            plate_region |= _box_mask((h, w), crude)
        if model:
            plate_region |= _box_mask((h, w), model, pad=PLATE_PAD)
        # Čísla majú ostrý okraj: mäkký prechod by nechal okraj čísla čitateľný.
        alpha = np.maximum(alpha, plate_region.astype(np.float32))

        return AnonymizeResult(
            image=blur_with_alpha(image, alpha),
            region=alpha >= 0.5,
            persons=found["persons"],
            vehicles=found["vehicles"],
            plates=len(model) if mode != "crude" else len(crude),
            plate_method=mode,
            boxes={"vehicles": found["vehicle_boxes"], "plates": found["plate_boxes"], "crude": crude},
        )

    def anonymize_file(self, path: str | Path, plates: str | None = None) -> AnonymizeResult:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Obrázok sa nepodarilo načítať.")
        return self.anonymize(image, plates=plates)
