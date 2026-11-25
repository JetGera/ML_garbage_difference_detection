"""Experiment: drobné masky istých detekcií vs. plošné prahy post-processingu (15.11.2026).

Motivácia
---------
`InstancePostprocessor` zahadzuje masky menšie ako `min_mask_area_px` (55 px) prenásobené
(dlhšia strana / `area_threshold_reference_side` 1024)^2 — pri 4032 px je to 853 px — a
k tomu tiery plocha + istota (`_filter_by_area_and_conf`, krok 4 „Drop instances that shrank
below min_area“). Na páre clean_45 (!masks_for_training/45, „before 1.JPG“, „mask 1.png“)
tak zmizlo 15 isto detegovaných ohorkov (istota 0.50–0.84, 280–700 px) a pár neprešiel
evidence gate. Literatúra uvádza, že prahy v pixeloch škálované s rozlíšením zabíjajú
drobný odpad. Produkcia sa NEMENÍ; toto je vopred zaregistrovaný experiment.

Vopred zaregistrované pravidlá (pevné pred meraním, nič sa ďalej neladí, žiadne varianty
pridané po pohľade na výsledky)
-------------------------------------------------------------------------------------------
  baseline  produkčná konfigurácia (get_effective_config(None)), bez zmeny.
  R1        inštancia s istotou >= 0.50 je vyňatá zo všetkých plošných vyradení
            (min_mask_area_px v kroku 1 aj 4, tiery micro/tiny/medium plocha + istota,
            tile_min_mask_area_px), nikdy však pod absolútnu podlahu 55 px pri plnom
            rozlíšení snímky.
  R2        plošné prahy sa škálujú s referenčnou stranou 2048 namiesto 1024 (pri tej
            istej snímke 4× menšie), všetko ostatné bez zmeny.

Výklad pravidiel v kóde (rozhodnutý pred meraním, pozri README v results/exp_small_mask)
  R1 – tiery istoty (0.05 / 0.20 / 0.12) sú všetky pod 0.50, takže inštanciu s istotou
       >= 0.50 v kroku 1 vyradí len `min_area`; výnimka teda znamená prah
       min(produkčný prah, 55 px pri plnom rozlíšení). Ak post-processing beží pre
       pamäťový rozpočet zmenšene, podlaha sa prepočíta na pracovné rozlíšenie.
       Rovnaký prah platí v kroku 4. Stropy „huge/oversized“ (podiel snímky) nie sú
       vyradenia malých masiek a ostávajú (v produkcii sú aj tak vypnuté, 1.1).
       `tile_min_mask_area_px` = 55 px na dlaždici v natívnom rozlíšení, čo je presne
       podlaha — R1 ho preto nemení a surová inferencia je pre všetky pravidlá tá istá.
  R2 – mení sa `_area_scale` (všetky plošné prahy, ktoré sa s ním škálujú: min_mask_area,
       tiery, aj horné hranice filtrov kamienkov/smietok a erózie). Lineárne vzdialenosti
       (`_side_scale`: medzera boxov pri zlučovaní, polomer dotyku) ostávajú pri 1024,
       lebo nie sú plošné prahy. `tile_min_mask_area_px` sa v produkcii neškáluje, ostáva.

Merania
-------
  masks         IoU / pixelová presnosť / FP inštancie proti GT maskám na 55 anotovaných
                pároch (rovnaká definícia ako tools/eval_cv.py: zjednotenie inštancií na
                snímke „pred“ proti GT zmenšenej na rozmer snímky; FP inštancia a pokrytie
                objektov ako tools/sweep_yolo26_postprocess.py), (a) nasadený detektor,
                (b) krížová validácia po scénach (results/cv/folds.json, zdravé modely
                weights/cluster_all: fold 0 sid 1, fold 1 sid 2, foldy 2–4 sid 0), každý model foldu
                len na svojich nevidených scénach.
  verdict       vplyv na verdikt na 123 pároch hodnotiacej populácie
                (hybrid_population.photo_population nad signals_p16full0.json). Nanovo sa
                počítajú len signály z detektora (yolo_area_removal, yolo_count_removal,
                before_inst, before_conf, before_area_ratio, fov_coverage), ostatné sa berú
                z keše; fúzia launcher.hybrid_fusion.fuse. Najprv kontrola, že baseline
                reprodukuje keš.
  verdict_cv    to isté s modelmi foldov na ich nevidených pároch proti keši
                results/signals_cv/signals_p28cv16_all.json (P28 = modely P27; príslušnosť k foldu
                z keší signals_p28cv16_fold<k>.json, ktoré sú inak zastarané).

Použitie (z projekt/, prostredie projekt-base):

    python tools/exp_small_mask_rule.py --part all --cache-dir <dočasný priečinok>
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))
sys.path.insert(0, str(_PROJEKT / "tools"))

# Prepínače z prostredia by zmenili produkčnú konfiguráciu — experiment beží na čistej.
for _name in list(os.environ):
    if _name.startswith("YOLO26_"):
        print(f"POZOR: ignorujem premennú prostredia {_name}={os.environ.pop(_name)}")

from extract_method_metrics import DEFAULT_DATASET_ROOT, discover_pairs  # noqa: E402
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.inference import run_predict  # noqa: E402
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from method_scripts.yolo26_seg.viz import iter_instance_masks  # noqa: E402
from sweep_yolo26_postprocess import (  # noqa: E402
    _compact, _expand, gt_components, instance_masks_at, load_gt, score,
)
from hybrid_population import NEG_KINDS, photo_population  # noqa: E402
from launcher.hybrid_fusion import fuse  # noqa: E402

AI_ROOT = _PROJEKT.parent
DATASET = AI_ROOT / "Dataset"
FAKES = _PROJEKT / "results" / "eval_hybrid" / "fakes_current"
SIGNALS = _PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
SIGNALS_CV = _PROJEKT / "results" / "signals_cv"
FOLDS = _PROJEKT / "results" / "cv" / "folds.json"
OUT = _PROJEKT / "results" / "exp_small_mask"
WEIGHTS = _PROJEKT / "weights"
DEPLOYED = WEIGHTS / "p16_full_s0_best.pt"
# Kanonická CV (P27/P28/P33): fold 0 sid 1, fold 1 sid 2, foldy 2–4 sid 0. Behy foldov 0 a 1
# so sidom 0 sa zrútili (NaN v strate, results/training_nan_audit.json); ich checkpointy ležia
# aj priamo vo weights/ a NESMÚ sa použiť. Zdravé modely sú vo weights/cluster_all/
# (foldy 2–4 bajtovo zhodné s weights/, overené md5).
FOLD_SEEDS = {0: 1, 1: 2, 2: 0, 3: 0, 4: 0}
FOLD_WEIGHTS = {k: WEIGHTS / "cluster_all" / f"p27_cv_fold{k}_p16full_s{s}_best.pt" for k, s in FOLD_SEEDS.items()}
CANONICAL_FOLDS = (0, 1, 2, 3, 4)

RULES = ("baseline", "R1", "R2")
SMALL_LITTER_SCENES = ("45", "43", "19", "44", "40", "47")
SIGNAL_KEYS = ("yolo_area_removal", "yolo_count_removal", "before_inst", "before_conf",
               "before_area_ratio", "fov_coverage")


# ----------------------------------------------------------------------------
# Pravidlá ako podtriedy produkčného post-processingu (produkčný kód sa nemení)
# ----------------------------------------------------------------------------

class R1Postprocessor(InstancePostprocessor):
    """R1: istota >= 0.50 → vyňatá z plošných vyradení, podlaha 55 px pri plnom rozlíšení."""

    EXEMPT_CONF = 0.50
    FLOOR_PX_FULL_RES = 55

    def _fit_mask_budget(self, masks, boxes, image_shape):
        out = super()._fit_mask_budget(masks, boxes, image_shape)
        scale = out[3]
        # Koľko pracovných pixelov zodpovedá jednému pixelu plného rozlíšenia.
        self._px_factor = 1.0 if scale == 1.0 else float(scale[0]) * float(scale[1])
        self._prod_min_area = None
        return out

    def _prod_min(self, image_shape) -> int:
        return max(1, int(round(int(self._cfg.get("min_mask_area_px", 55)) * self._area_scale(image_shape))))

    def _exempt_min(self, image_shape) -> int:
        floor = max(1, int(round(self.FLOOR_PX_FULL_RES * getattr(self, "_px_factor", 1.0))))
        return min(self._prod_min(image_shape), floor)

    def _filter_by_area_and_conf(self, masks, confs, image_shape):
        keep = super()._filter_by_area_and_conf(masks, confs, image_shape)
        kept = set(keep)
        cfg = self._cfg
        floor = self._exempt_min(image_shape)
        image_area = max(1, image_shape[0] * image_shape[1])
        huge_frac = float(cfg.get("huge_object_mask_image_fraction", 0.15))
        huge_conf = float(cfg.get("huge_object_confidence_threshold", 0.55))
        over_frac = float(cfg.get("oversized_object_mask_image_fraction", 0.20))
        over_conf = float(cfg.get("oversized_object_confidence_threshold", 0.70))
        for i, mask in enumerate(masks):
            conf = float(confs[i])
            if i in kept or conf < self.EXEMPT_CONF:
                continue
            area = int(np.count_nonzero(mask))
            if area < floor:
                continue
            frac = area / image_area
            if (frac >= over_frac and conf < over_conf) or (frac >= huge_frac and conf < huge_conf):
                continue
            keep.append(i)
        return sorted(keep)

    def _scaled_px(self, key, image_shape, fallback=0):
        # Krok 4 (jediný volajúci s týmto kľúčom): pre všetkých podlaha, produkčný prah
        # pre neisté inštancie sa doplní v _reject_fp, ktorý nasleduje hneď po kroku 4.
        if key == "min_mask_area_px":
            self._prod_min_area = self._prod_min(image_shape)
            return self._exempt_min(image_shape)
        return super()._scaled_px(key, image_shape, fallback)

    def _reject_fp(self, boxes, confs, cls_ids, masks, image_shape):
        prod_min = getattr(self, "_prod_min_area", None)
        if prod_min is not None and boxes.shape[0]:
            keep = [i for i in range(boxes.shape[0])
                    if float(confs[i]) >= self.EXEMPT_CONF or int(np.count_nonzero(masks[i])) >= prod_min]
            if len(keep) < boxes.shape[0]:
                k = np.asarray(keep, dtype=np.int32)
                boxes, confs, cls_ids, masks = boxes[k], confs[k], cls_ids[k], masks[k]
        return super()._reject_fp(boxes, confs, cls_ids, masks, image_shape)


class R2Postprocessor(InstancePostprocessor):
    """R2: plošné prahy škálované s referenčnou stranou 2048; lineárne vzdialenosti pri 1024."""

    REFERENCE_SIDE = 2048

    def _area_scale(self, image_shape):
        return (max(image_shape[0], image_shape[1]) / float(self.REFERENCE_SIDE)) ** 2

    def _side_scale(self, image_shape):
        return float(np.sqrt(InstancePostprocessor._area_scale(self, image_shape)))


POSTPROCESSORS = {"baseline": InstancePostprocessor, "R1": R1Postprocessor, "R2": R2Postprocessor}


# ----------------------------------------------------------------------------
# Detektor + keš surových predikcií (pred post-processingom; je spoločná všetkým pravidlám)
# ----------------------------------------------------------------------------

class Detector:
    def __init__(self, weights: Path, cache_dir: Path, device: str) -> None:
        self.weights = weights
        self.cache_dir = cache_dir / weights.stem
        self.device = device
        self._model = None

    def _model_obj(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights), task="segment")
        return self._model

    def release(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def raw(self, image_path: Path, image: np.ndarray, cfg: dict):
        key = hashlib.md5(str(image_path.resolve()).encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"{key}.pkl"
        if path.exists():
            with path.open("rb") as handle:
                return pickle.load(handle)
        res, _ms, _tiles = run_predict(self._model_obj(), image, self.device, None, cfg)
        packed = _compact(res)
        del res
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(packed, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return packed


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # rovnako ako Yolo26SegRunner._read_color_image
    if image is None:
        raise ValueError(f"nečitateľná snímka: {path}")
    return image


def apply_rules(packed: dict, image: np.ndarray, cfg: dict) -> dict:
    """{pravidlo: _SimpleResult}; surový výsledok sa pre každé pravidlo rozbalí nanovo."""
    out = {}
    for rule in RULES:
        out[rule] = POSTPROCESSORS[rule](cfg).run(_expand(packed), image.shape[:2], image=image)
    return out


def summarize(result, image_shape) -> tuple[dict, np.ndarray]:
    """Veličiny, ktoré hybrid berie z detektora (ako Yolo26SegRunner._summarize_prediction)."""
    h, w = image_shape[:2]
    union = np.zeros((h, w), dtype=bool)
    for mask in iter_instance_masks(result, (h, w)):
        union |= mask
    confs = np.asarray(result.boxes.conf)
    area = int(np.count_nonzero(union))
    return {
        "inst": int(len(np.asarray(result.boxes.cls))),
        "mean_conf": round(float(confs.mean()) if confs.size else 0.0, 6),
        "area_px": area,
        "area_ratio": round(area / max(h * w, 1), 6),
    }, union


def pixel_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Rovnaká definícia ako tools/eval_cv._pixel_metrics."""
    inter = float(np.count_nonzero(gt & pred))
    gt_px = float(np.count_nonzero(gt))
    pred_px = float(np.count_nonzero(pred))
    union = gt_px + pred_px - inter
    return {"iou": inter / union if union else 0.0,
            "precision": inter / pred_px if pred_px else 0.0,
            "recall": inter / gt_px if gt_px else 0.0}


def local(path: str) -> Path:
    """Cesta z keše signálov (klaster) → lokálna (ako tools/eval_removed_matching.local)."""
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    return FAKES / Path(path).name


def folder_of(pair_id: str) -> str:
    return pair_id.split("#", 1)[0]


# ----------------------------------------------------------------------------
# 1. Masky proti GT
# ----------------------------------------------------------------------------

def population_positive_afters() -> dict[str, Path]:
    """{pair_id: snímka „po“} pre anotované páry, ktoré sú v populácii poctivým upratovaním."""
    records = json.loads(SIGNALS.read_text(encoding="utf-8"))
    kept, _, _ = photo_population(records)
    out = {}
    for r in kept:
        if r["label"] == 1 and r["kind"] == "cleaned" and r["id"].startswith("clean_") \
                and not r["id"].startswith("clean_extra_"):
            out[r["id"][len("clean_"):]] = local(r["after"])
    return out


def eval_masks(detector: Detector, pairs: list[dict], cfg: dict, honest_afters: dict[str, Path]) -> dict:
    per_pair: dict[str, dict] = {}
    for index, pair in enumerate(pairs, start=1):
        pid = str(pair["pair_id"])
        t0 = time.time()
        image = read_image(Path(pair["before_path"]))
        gt = load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
        comps = gt_components(gt)
        packed = detector.raw(Path(pair["before_path"]), image, cfg)
        results = apply_rules(packed, image, cfg)
        entry: dict = {"raw_inst": len(packed["crops"])}
        for rule, res in results.items():
            summ, union = summarize(res, image.shape)
            inst = instance_masks_at(res, gt.shape)
            sc = score(inst, gt, comps)
            pm = pixel_metrics(gt, union)
            entry[rule] = {**pm, "fp": sc["fp"], "inst": sc["inst"], "obj": sc["obj"],
                           "hit30": sc["hit30"], "hit90": sc["hit90"], "before_area_ratio": summ["area_ratio"],
                           "before_conf": summ["mean_conf"]}
            del inst, union
        del results
        after_path = honest_afters.get(pid)
        if after_path is not None:
            after_img = read_image(after_path)
            after_res = apply_rules(detector.raw(after_path, after_img, cfg), after_img, cfg)
            for rule, res in after_res.items():
                summ, _ = summarize(res, after_img.shape)
                entry[rule]["after_inst"] = summ["inst"]
                entry[rule]["after_area_ratio"] = summ["area_ratio"]
            entry["honest_after"] = str(after_path.relative_to(AI_ROOT))
            del after_res, after_img
        per_pair[pid] = entry
        gc.collect()
        b, r1, r2 = (entry[k]["iou"] for k in RULES)
        print(f"  [{index}/{len(pairs)}] {pid:>8}  IoU base {b:.3f}  R1 {r1:.3f}  R2 {r2:.3f}  "
              f"({time.time() - t0:.1f} s)", flush=True)
    return per_pair


def summarize_masks(per_pair: dict[str, dict]) -> dict:
    try:
        from scipy.stats import wilcoxon
    except ImportError:  # pragma: no cover
        wilcoxon = None
    ids = sorted(per_pair)
    out = {}
    base = np.array([per_pair[p]["baseline"]["iou"] for p in ids])
    for rule in RULES:
        rows = [per_pair[p][rule] for p in ids]
        iou = np.array([r["iou"] for r in rows])
        diff = iou - base
        honest = [r for r in rows if "after_inst" in r]
        p_value = None
        if wilcoxon is not None and rule != "baseline" and np.any(np.abs(diff) > 0):
            p_value = float(wilcoxon(diff, zero_method="zsplit").pvalue)
        out[rule] = {
            "n": len(ids),
            "iou": float(iou.mean()),
            "precision": float(np.mean([r["precision"] for r in rows])),
            "recall": float(np.mean([r["recall"] for r in rows])),
            "fp_inst_before": int(sum(r["fp"] for r in rows)),
            "inst_before": int(sum(r["inst"] for r in rows)),
            "obj": int(sum(r["obj"] for r in rows)),
            "hit30": int(sum(r["hit30"] for r in rows)),
            "hit90": int(sum(r["hit90"] for r in rows)),
            "better": int((diff > 1e-4).sum()),
            "worse": int((diff < -1e-4).sum()),
            "p_wilcoxon": p_value,
            "honest_after_n": len(honest),
            "honest_after_inst": int(sum(r["after_inst"] for r in honest)),
            "honest_after_with_detection": int(sum(r["after_inst"] > 0 for r in honest)),
            "honest_after_area_ratio_mean": float(np.mean([r["after_area_ratio"] for r in honest])) if honest else None,
        }
    return out


def scene_table(per_pair: dict[str, dict]) -> dict:
    out = {}
    for pid, e in sorted(per_pair.items()):
        if folder_of(pid) not in SMALL_LITTER_SCENES and all(
                abs(e[r]["iou"] - e["baseline"]["iou"]) <= 1e-4 for r in RULES):
            continue
        out[pid] = {r: {k: e[r][k] for k in ("iou", "precision", "inst", "fp", "hit90", "obj")
                        if k in e[r]} | ({"after_inst": e[r]["after_inst"]} if "after_inst" in e[r] else {})
                    for r in RULES}
    return out


def part_masks(args, cfg) -> dict:
    pairs, _ = discover_pairs(DEFAULT_DATASET_ROOT)
    if args.limit:
        pairs = pairs[: args.limit]
    honest = population_positive_afters()
    result: dict = {"pairs": len(pairs)}

    print(f"== (a) nasadený detektor {DEPLOYED.name}, {len(pairs)} párov ==", flush=True)
    det = Detector(DEPLOYED, args.cache_dir, args.device)
    deployed = eval_masks(det, pairs, cfg, honest)
    det.release()
    result["deployed"] = {"weights": DEPLOYED.name, "summary": summarize_masks(deployed),
                          "scenes": scene_table(deployed), "per_pair": deployed}

    folds = json.loads(FOLDS.read_text(encoding="utf-8"))["folds"]
    cv_pairs: dict[str, dict] = {}
    fold_of: dict[str, int] = {}
    for fold in folds:
        k = int(fold["fold"])
        mine = [p for p in pairs if folder_of(str(p["pair_id"])) in set(fold["folders"])]
        if not mine:
            continue
        print(f"== (b) fold {k}: {FOLD_WEIGHTS[k].name}, {len(mine)} nevidených párov ==", flush=True)
        det = Detector(FOLD_WEIGHTS[k], args.cache_dir, args.device)
        got = eval_masks(det, mine, cfg, honest)
        det.release()
        for pid, e in got.items():
            cv_pairs[pid] = e
            fold_of[pid] = k
    result["cv"] = {
        "fold_weights": {k: str(FOLD_WEIGHTS[k].relative_to(_PROJEKT)) for k in range(5)},
        "summary": summarize_masks(cv_pairs) if cv_pairs else None,
        "scenes": scene_table(cv_pairs),
        "fold_of": fold_of,
        "per_pair": cv_pairs,
    }
    return result


# ----------------------------------------------------------------------------
# 2. Verdikt
# ----------------------------------------------------------------------------

class Aligner:
    """Prekryv záberu „po“ v súradniciach „pred“ (LoFTR), s diskovou kešou."""

    def __init__(self, cache_dir: Path, device: str) -> None:
        self.cache_dir = cache_dir / "align"
        self.device = device
        self._matcher = None

    def overlap(self, before: Path, after: Path) -> np.ndarray | None:
        key = hashlib.md5(f"{before.resolve()}|{after.resolve()}".encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"{key}.pkl"
        if path.exists():
            with path.open("rb") as handle:
                packed = pickle.load(handle)
        else:
            if self._matcher is None:
                from launcher.shared_models import get_scene_matcher
                self._matcher = get_scene_matcher(device=self.device)
            aligned = self._matcher.align_pair(before, after)
            if aligned is None:
                packed = None
            else:
                ov = aligned["overlap_mask"] > 0
                packed = (ov.shape, np.packbits(ov, axis=None))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                pickle.dump(packed, handle, protocol=pickle.HIGHEST_PROTOCOL)
        if packed is None:
            return None
        shape, bits = packed
        return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)


def fov_coverage(union: np.ndarray, overlap_fn) -> float | None:
    """Ako launcher.hybrid_signals.litter_fov_coverage, len maska nejde cez PNG súbor."""
    if int(np.count_nonzero(union)) == 0:
        return 1.0
    overlap = overlap_fn()
    if overlap is None:
        return None
    h, w = overlap.shape[:2]
    small = cv2.resize(union.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    total = int(np.count_nonzero(small))
    if total == 0:
        return 1.0
    return round(float(np.count_nonzero(small & overlap)) / total, 4)


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def detector_signals(b: dict, a: dict) -> dict:
    """Ako launcher/method_scripts/hybrid.py (úbytok z podielu plochy záberu)."""
    br, ar = b["area_ratio"], a["area_ratio"]
    if br > 0:
        removal = _clamp01((br - ar) / br)
    else:
        removal = _clamp01((b["area_px"] - a["area_px"]) / b["area_px"]) if b["area_px"] > 0 else 0.0
    bc, ac = b["inst"], a["inst"]
    return {
        "yolo_area_removal": removal,
        "yolo_count_removal": _clamp01((bc - ac) / bc) if bc > 0 else 0.0,
        "before_inst": bc,
        "before_conf": b["mean_conf"],
        "before_area_ratio": b["area_ratio"],
    }


def recompute_signals(records: list[dict], detector: Detector, aligner: Aligner, cfg: dict) -> dict:
    """{id: {pravidlo: detektorové signály + after_inst}}."""
    out = {}
    for index, rec in enumerate(records, start=1):
        t0 = time.time()
        before, after = local(rec["before"]), local(rec["after"])
        b_img = read_image(before)
        b_res = apply_rules(detector.raw(before, b_img, cfg), b_img, cfg)
        b_sum, b_union = {}, {}
        for rule, res in b_res.items():
            b_sum[rule], b_union[rule] = summarize(res, b_img.shape)
        del b_res, b_img
        a_img = read_image(after)
        a_res = apply_rules(detector.raw(after, a_img, cfg), a_img, cfg)
        a_sum = {rule: summarize(res, a_img.shape)[0] for rule, res in a_res.items()}
        del a_res, a_img
        cached_overlap: list = []

        def overlap_fn():
            if not cached_overlap:
                cached_overlap.append(aligner.overlap(before, after))
            return cached_overlap[0]

        entry = {}
        for rule in RULES:
            sig = detector_signals(b_sum[rule], a_sum[rule])
            sig["fov_coverage"] = fov_coverage(b_union[rule], overlap_fn)
            sig["after_inst"] = a_sum[rule]["inst"]
            sig["after_area_ratio"] = a_sum[rule]["area_ratio"]
            entry[rule] = sig
        out[rec["id"]] = entry
        del b_union
        gc.collect()
        c = rec["signals"]
        print(f"  [{index}/{len(records)}] {rec['id']:>22} {rec['kind']:>15}  inst cache {c['before_inst']} / "
              f"base {entry['baseline']['before_inst']} / R1 {entry['R1']['before_inst']} / "
              f"R2 {entry['R2']['before_inst']}  ({time.time() - t0:.1f} s)", flush=True)
    return out


def reproduction(records: list[dict], recomputed: dict) -> dict:
    """Max. absolútne rozdiely baseline (lokálne) proti keši + zhoda verdiktov."""
    diffs: dict[str, list] = {k: [] for k in SIGNAL_KEYS}
    none_mismatch = []
    verdict_mismatch = []
    for rec in records:
        new = recomputed[rec["id"]]["baseline"]
        old = rec["signals"]
        for k in SIGNAL_KEYS:
            o, n = old.get(k), new.get(k)
            if o is None or n is None:
                if (o is None) != (n is None):
                    none_mismatch.append((rec["id"], k, o, n))
                continue
            diffs[k].append((abs(float(o) - float(n)), rec["id"]))
        v_old = fuse(old).verdict == "cleaned"
        v_new = fuse({**old, **{k: new[k] for k in SIGNAL_KEYS}}).verdict == "cleaned"
        if v_old != v_new:
            verdict_mismatch.append({"id": rec["id"], "kind": rec["kind"], "cached": v_old, "recomputed": v_new})
    out = {}
    for k, vals in diffs.items():
        vals.sort(reverse=True)
        out[k] = {"max_abs": vals[0][0] if vals else None, "argmax": vals[0][1] if vals else None,
                  "n_gt_0.01": sum(v > 0.01 for v, _ in vals),
                  "top5": [(round(v, 6), i) for v, i in vals[:5]]}
    return {"per_signal": out, "none_mismatch": none_mismatch, "verdict_mismatch": verdict_mismatch}


def verdict_metrics(records: list[dict], recomputed: dict | None, rule: str | None) -> tuple[dict, dict]:
    dec, detail = {}, {}
    for rec in records:
        sig = dict(rec["signals"])
        if recomputed is not None:
            sig.update({k: recomputed[rec["id"]][rule][k] for k in SIGNAL_KEYS})
        f = fuse(sig)
        dec[rec["id"]] = f.verdict == "cleaned"
        detail[rec["id"]] = {"verdict": f.verdict, "score": f.score, "no_evidence": f.no_evidence,
                             "out_of_frame": f.out_of_frame}
    pos = [r["id"] for r in records if r["label"] == 1]
    neg = [r["id"] for r in records if r["label"] == 0]
    sens = sum(dec[i] for i in pos) / len(pos) if pos else float("nan")
    spec = sum(not dec[i] for i in neg) / len(neg) if neg else float("nan")
    gated_pos = sum(detail[i]["no_evidence"] for i in pos)
    return {"n_pos": len(pos), "n_neg": len(neg), "sensitivity": sens, "specificity": spec,
            "balanced": (sens + spec) / 2, "tp": sum(dec[i] for i in pos), "tn": sum(not dec[i] for i in neg),
            "evidence_gate_rejected_pos": gated_pos}, detail


def mcnemar_exact(a_ok: list[bool], b_ok: list[bool]) -> dict:
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    p = 1.0
    if b + c:
        n, k = b + c, min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"base_right_rule_wrong": b, "rule_right_base_wrong": c, "p": p}


def verdict_report(records: list[dict], recomputed: dict) -> dict:
    report = {"reproduction": reproduction(records, recomputed)}
    cached, cached_detail = verdict_metrics(records, None, None)
    report["cached"] = cached
    metrics, details = {}, {}
    for rule in RULES:
        metrics[rule], details[rule] = verdict_metrics(records, recomputed, rule)
    report["metrics"] = metrics
    label = {r["id"]: r["label"] for r in records}
    kind = {r["id"]: r["kind"] for r in records}
    flips = {}
    for rule in ("R1", "R2"):
        rows = []
        for rid in sorted(label):
            vb, vr = details["baseline"][rid], details[rule][rid]
            if vb["verdict"] != vr["verdict"] or vb["no_evidence"] != vr["no_evidence"]:
                rb, rr = recomputed[rid]["baseline"], recomputed[rid][rule]
                rows.append({"id": rid, "kind": kind[rid], "label": label[rid],
                             "baseline": vb["verdict"], rule: vr["verdict"],
                             "score": [vb["score"], vr["score"]],
                             "gate": [vb["no_evidence"], vr["no_evidence"]],
                             "before_inst": [rb["before_inst"], rr["before_inst"]],
                             "before_conf": [rb["before_conf"], rr["before_conf"]],
                             "before_area_ratio": [rb["before_area_ratio"], rr["before_area_ratio"]],
                             "yolo_area_removal": [round(rb["yolo_area_removal"], 4), round(rr["yolo_area_removal"], 4)]})
        flips[rule] = rows
        ok_b = [(details["baseline"][i]["verdict"] == "cleaned") == bool(label[i]) for i in sorted(label)]
        ok_r = [(details[rule][i]["verdict"] == "cleaned") == bool(label[i]) for i in sorted(label)]
        metrics[rule]["mcnemar_vs_baseline"] = mcnemar_exact(ok_b, ok_r)
    report["flips"] = flips
    honest = [r["id"] for r in records if r["label"] == 1]
    report["honest_after"] = {rule: {
        "n": len(honest),
        "inst": int(sum(recomputed[i][rule]["after_inst"] for i in honest)),
        "with_detection": int(sum(recomputed[i][rule]["after_inst"] > 0 for i in honest)),
        "area_ratio_mean": float(np.mean([recomputed[i][rule]["after_area_ratio"] for i in honest])) if honest else None,
    } for rule in RULES}
    report["details"] = details
    report["recomputed"] = recomputed
    return report


def population(records: list[dict]) -> list[dict]:
    kept, _, _ = photo_population(records)
    return [r for r in kept if r.get("signals") and not r.get("error")
            and (r["label"] == 1 or r.get("kind") in NEG_KINDS)]


def part_verdict(args, cfg) -> dict:
    records = population(json.loads(SIGNALS.read_text(encoding="utf-8")))
    if args.limit:
        records = records[: args.limit]
    print(f"== verdikt, nasadený detektor, {len(records)} párov ==", flush=True)
    det = Detector(DEPLOYED, args.cache_dir, args.device)
    aligner = Aligner(args.cache_dir, args.device)
    recomputed = recompute_signals(records, det, aligner, cfg)
    det.release()
    return {"signals": str(SIGNALS.relative_to(_PROJEKT)), "weights": DEPLOYED.name,
            **verdict_report(records, recomputed)}


def part_verdict_cv(args, cfg) -> dict:
    # Keše foldov (signals_p28cv16_fold<k>.json, 28.–29.09.2026) sú zastarané: neprešli neskoršími
    # prepočtami (p32, pomer plochy záberu, EfficientNet p37), takže ich detektorové aj holistické
    # signály nezodpovedajú dnešnému kódu. Aktuálna je zlúčená signals_p28cv16_all.json
    # (01.11.2026); z keší foldov sa berie len príslušnosť páru k foldu (záznamy bez copied_from).
    consolidated = {r["id"]: r for r in json.loads((SIGNALS_CV / "signals_p28cv16_all.json").read_text(encoding="utf-8"))}
    aligner = Aligner(args.cache_dir, args.device)
    all_records, all_recomputed, per_fold = [], {}, {}
    for k in CANONICAL_FOLDS:
        path = SIGNALS_CV / f"signals_p28cv16_fold{k}.json"
        fresh = [consolidated[r["id"]] for r in json.loads(path.read_text(encoding="utf-8"))
                 if "copied_from" not in r and r["id"] in consolidated]
        records = population(fresh)
        if args.limit:
            records = records[: args.limit]
        print(f"== verdikt CV, fold {k}: {FOLD_WEIGHTS[k].name}, {len(records)} párov ({path.name}) ==", flush=True)
        det = Detector(FOLD_WEIGHTS[k], args.cache_dir, args.device)
        recomputed = recompute_signals(records, det, aligner, cfg)
        det.release()
        per_fold[k] = len(records)
        all_records.extend(records)
        all_recomputed.update(recomputed)
    return {"folds": list(CANONICAL_FOLDS), "pairs_per_fold": per_fold,
            "fold_weights": {k: str(FOLD_WEIGHTS[k].relative_to(_PROJEKT)) for k in CANONICAL_FOLDS},
            **verdict_report(all_records, all_recomputed)}


# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("masks", "verdict", "verdict_cv", "all"), default="all")
    parser.add_argument("--cache-dir", type=Path, default=OUT / "_cache",
                        help="keš surových predikcií a zarovnaní (veľká, nepatrí do výsledkov)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="len prvých N párov (skúška)")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    cfg = get_effective_config(None)
    # Kontrola, že beží produkčná konfigurácia (žiadne prepínače z prostredia).
    assert cfg["min_mask_area_px"] == 55 and cfg["area_threshold_reference_side"] == 1024
    assert cfg["merge_touching"] and cfg["tile_mask_union"] and cfg["merge_touching_rescue_low_conf"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    parts = ("masks", "verdict", "verdict_cv") if args.part == "all" else (args.part,)
    for part in parts:
        t0 = time.time()
        payload = {"masks": part_masks, "verdict": part_verdict, "verdict_cv": part_verdict_cv}[part](args, cfg)
        payload["elapsed_s"] = round(time.time() - t0, 1)
        out = args.out_dir / f"{part}{suffix}.json"
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        print(f"zapísané: {out}", flush=True)


if __name__ == "__main__":
    main()
