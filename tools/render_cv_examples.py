"""Vizuálne porovnanie dvoch receptov detektora na scénach, ktoré model nevidel.

Každú scénu segmentuje model foldu krížovej validácie, ktorý jej scénu pri učení nevidel
(P24 = recept dodávaného modelu, P27 = výskumný recept s BePLi), v zmrazenom nastavení
postprocesu. Hotové modely sa nepoužívajú zámerne: 45 z 55 scén videli pri učení a obrázok
by ukazoval zapamätanie, nie správanie na novom mieste.

Výstup: `thesis/figures/segmentation-examples-<i>.jpg`, po šesť scén na stranu — riadok na
scénu, stĺpce: fotografia s obrysom ručnej masky, recept bez BePLi, recept s BePLi. Predikcia
je nepriehľadná mapa chýb: správne nájdené (zelená), falošná detekcia (purpurová), prehliadnuté
(žltá). Výrez okolo odpadu. IoU v titulkoch je z oficiálneho vyhodnotenia (`results/cv/*.json`);
skript ho prepočíta aj sám a pri rozdiele nad 0.02 varuje.

Scény sa vyberajú len z fotografií autora (EXIF iPhone, scény 18–50 okrem 32): fotky
z internetu sa v práci zverejniť nesmú. Predvolene `--auto 12`: scény zoradené podľa rozdielu
IoU (s BePLi − bez) a z poradia sa vezme 12 rovnomerne rozložených — výber tak zachová pomer
výhier a prehier celého súboru a nedá sa ním „vybrať, čo vyzerá dobre".

    python tools/render_cv_examples.py                      # --auto 12
    python tools/render_cv_examples.py --scenes 39 21 36
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))

from launcher.method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from launcher.method_scripts.yolo26_seg.inference import run_predict  # noqa: E402
from launcher.method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from launcher.method_scripts.yolo26_seg.runner import Yolo26SegRunner  # noqa: E402

DATASET = _PROJEKT.parent / "Dataset" / "!masks_for_training"
WEIGHTS = _PROJEKT / "weights" / "cluster_all"
CV = _PROJEKT / "results" / "cv"
OUT = _PROJEKT.parent.parent / "thesis" / "figures" / "segmentation-examples.jpg"
CACHE = _PROJEKT / "results" / "cv" / "examples"

# Fold → váhy, ktoré sa započítali do krížovej validácie (zrútené behy nahradené podľa
# pravidla „najlepšia epocha <= 15": P24 fold 3 sid 1, P27 fold 0 sid 1 a fold 1 sid 2).
RECIPES = {
    "current": ("bez BePLi", "scene_cv.json",
                {0: "p24_cv_fold0_mix_s0", 1: "p24_cv_fold1_mix_s0", 2: "p24_cv_fold2_mix_s0",
                 3: "p24_cv_fold3_mix_s1", 4: "p24_cv_fold4_mix_s0"}),
    "bepli": ("s BePLi", "scene_cv_p16.json",
              {0: "p27_cv_fold0_p16full_s1", 1: "p27_cv_fold1_p16full_s2", 2: "p27_cv_fold2_p16full_s0",
               3: "p27_cv_fold3_p16full_s0", 4: "p27_cv_fold4_p16full_s0"}),
}
# Fotografie autora (EXIF Apple iPhone 13 Pro); ostatné scény sú z internetu a v práci sa
# zobraziť nesmú. Páry „#2" (druhá fotografia tej istej scény) sa neukazujú.
OWN_SCENES = [str(n) for n in range(18, 51) if n != 32] + ["25 bad", "25 easy"]
OWN_SCENES.remove("25")


def auto_scenes(n: int) -> list[str]:
    """n scén rovnomerne rozložených v poradí podľa rozdielu IoU (s BePLi − bez)."""
    per = {key: json.loads((CV / RECIPES[key][1]).read_text(encoding="utf-8"))["per_pair"] for key in RECIPES}
    ranked = sorted((per["bepli"][s][0] - per["current"][s][0], s) for s in OWN_SCENES
                    if s in per["bepli"] and s in per["current"])
    idx = np.linspace(0, len(ranked) - 1, n).round().astype(int)
    return [ranked[i][1] for i in sorted(set(idx), reverse=True)]


def scene_files(scene: str) -> tuple[Path, Path]:
    folder = DATASET / scene
    files = sorted(p for p in folder.iterdir() if p.is_file())
    masks = [p for p in files if "mask" in p.name.lower()]
    befores = [p for p in files if "before" in p.name.lower() and p not in masks]
    if not masks or not befores:
        raise SystemExit(f"scéna {scene}: chýba snímka pred alebo maska")
    return befores[0], masks[0]


def predict_mask(runner, model, device, class_ids, cfg, image) -> np.ndarray:
    raw, _, _ = run_predict(model, image, device, class_ids, cfg)
    result = InstancePostprocessor(cfg).run(raw, image.shape[:2], image=image)
    masks = np.asarray(result.masks.data).astype(bool)
    union = masks.any(axis=0) if masks.shape[0] else np.zeros(image.shape[:2], bool)
    union = union.reshape(union.shape[:2])  # niektoré cesty vracajú [H, W, 1]
    if union.shape != image.shape[:2]:
        union = cv2.resize(union.astype(np.uint8), (image.shape[1], image.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    return union


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.squeeze(a), np.squeeze(b)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def compute(scenes: list[str]) -> dict:
    folds = {g: f["fold"] for f in json.loads((CV / "folds.json").read_text(encoding="utf-8"))["folds"]
             for g in f["folders"]}
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = get_effective_config()
    out = {}
    for key, (_, _, weights) in RECIPES.items():
        for scene in scenes:
            cached = CACHE / f"{key}_{scene}.png"
            if cached.exists():
                continue
            k = folds[scene]
            runner = Yolo26SegRunner("yolo26_seg", weights_path=WEIGHTS / f"{weights[k]}_best.pt")
            model = runner._load_model()
            before, _ = scene_files(scene)
            image = cv2.imread(str(before), cv2.IMREAD_COLOR)
            mask = predict_mask(runner, model, runner._resolve_device(), runner._resolve_class_ids(model),
                                cfg, image)
            cv2.imwrite(str(cached), mask.astype(np.uint8) * 255)
            print(f"{key:8s} scéna {scene:>4} fold {k}: {weights[k]}")
    for scene in scenes:
        before, gt_path = scene_files(scene)
        image = cv2.imread(str(before), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        gt = np.squeeze(cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
        preds = {key: np.squeeze(cv2.imread(str(CACHE / f"{key}_{scene}.png"), cv2.IMREAD_GRAYSCALE) > 0)
                 for key in RECIPES}
        official = {key: json.loads((CV / RECIPES[key][1]).read_text(encoding="utf-8"))["per_pair"][scene][0]
                    for key in RECIPES}
        for key in RECIPES:
            local = iou(preds[key], gt)
            if abs(local - official[key]) > 0.02:
                print(f"POZOR: scéna {scene}, {key}: IoU lokálne {local:.3f}, oficiálne {official[key]:.3f}")
        out[scene] = (image, gt, preds, official)
    return out


def crop_box(gt, preds, shape, pad=0.15, min_side=0.35):
    any_mask = gt.copy()
    for p in preds.values():
        any_mask |= p
    h, w = shape
    if not any_mask.any():
        return 0, h, 0, w
    ys, xs = np.nonzero(any_mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ch = max(y1 - y0, int(min_side * h)) * (1 + 2 * pad)
    cw = max(x1 - x0, int(min_side * w)) * (1 + 2 * pad)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top, left = int(max(0, cy - ch / 2)), int(max(0, cx - cw / 2))
    return top, int(min(h, top + ch)), left, int(min(w, left + cw))


TP, FP, FN = (40, 210, 70), (255, 0, 200), (255, 215, 0)   # RGB: zelená, purpurová, žltá


def _outline(out, mask, color, thickness):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, thickness)


def overlay(image, gt, pred=None):
    out = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    t = max(3, int(round(max(image.shape[:2]) / 450)))
    if pred is None:                                     # fotografia s obrysom ručnej masky
        _outline(out, gt, FN, t)
        return out
    for mask, color in ((gt & pred, TP), (pred & ~gt, FP), (gt & ~pred, FN)):
        out[mask] = color
        _outline(out, mask, color, t)                   # obrys zviditeľní aj drobné kúsky
    return out


def render(data: dict, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = list(data.items())
    pages = [items[i:i + 6] for i in range(0, len(items), 6)]
    written = []
    for p, page in enumerate(pages, 1):
        fig, axes = plt.subplots(len(page), 3, figsize=(7.2, 2.25 * len(page)))
        axes = np.atleast_2d(axes)
        for r, (scene, (image, gt, preds, official)) in enumerate(page):
            top, bottom, left, right = crop_box(gt, preds, image.shape[:2])
            panels = [(overlay(image, gt), f"Scéna {scene}")]
            for key, (label, _, _) in RECIPES.items():
                panels.append((overlay(image, gt, preds[key]), f"{label}, IoU {official[key]:.2f}".replace(".", ",")))
            for c, (img, title) in enumerate(panels):
                crop = img[top:bottom, left:right]
                scale = 700 / max(crop.shape[:2])
                crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                                  interpolation=cv2.INTER_AREA)
                ax = axes[r, c]
                ax.imshow(crop)
                ax.set_title(title, fontsize=7.5)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.4)
        target = out.with_name(f"{out.stem}-{p}{out.suffix}") if len(pages) > 1 else out
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=220, pil_kwargs={"quality": 88})
        plt.close(fig)
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--auto", type=int, default=12, help="počet rovnomerne vybraných scén")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    scenes = args.scenes or auto_scenes(args.auto)
    print("scény:", ", ".join(scenes))
    for path in render(compute(scenes), args.out):
        print("uložené", path)


if __name__ == "__main__":
    main()
