"""Sweep variantov post-processingu yolo26_seg proti GT maskám na všetkých anotovaných pároch.

Surová inferencia (pred post-processingom) sa spustí raz na snímku "pred" a uloží sa na disk
v kompaktnej podobe (každá maska orezaná na svoj box), potom sa na ňu aplikuje každý variant
post-processingu. Varianty, ktoré menia samotnú inferenciu (napr. zjednotenie masiek pri NMS
dlaždíc), majú vlastnú keš.

Metriky na pár (proti GT maske, rovnako ako tools/eval_cv.py: GT sa zmenší na rozmer snímky):
  iou / prec / rec        — pixelové, zjednotenie všetkých inštancií proti GT
  obj, hit30, hit90       — počet GT objektov (súvislé komponenty >= 50 px) a koľko z nich je
                            pokrytých predikciou aspoň na 30 % / 90 % plochy
  fp                      — predikované inštancie, ktorých < 10 % plochy leží v GT
  inst                    — počet predikovaných inštancií

Použitie (z projekt/, prostredie projekt-base):

    python tools/sweep_yolo26_postprocess.py --weights weights/p16_full_s0_best.pt
    python tools/sweep_yolo26_postprocess.py --variants baseline merge_touching --max-pairs 5
    python tools/sweep_yolo26_postprocess.py --overlays 5 --overlay-variant both
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

from extract_method_metrics import DEFAULT_DATASET_ROOT, discover_pairs  # noqa: E402
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.inference import (  # noqa: E402
    _should_use_tiling, collect_tile_detections, finalize_tiled, run_predict,
)
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from method_scripts.yolo26_seg.types import _SimpleBoxes, _SimpleMasks, _SimpleResult  # noqa: E402

DEFAULT_WEIGHTS = _PROJEKT / "weights" / "p16_full_s0_best.pt"
DEFAULT_OUT = _PROJEKT / "results" / "mask_fragments"
GT_MIN_COMPONENT_PX = 50

# Varianty inferencie: menia surové predikcie, preto každý má vlastnú keš.
# Prepínače z prostredia (YOLO26_*) sa tu prebíjajú explicitne, aby výsledok nezávisel od shellu.
PREDICT_VARIANTS: dict[str, dict] = {
    "normal": {"tile_mask_union": False},
    "tile_union": {"tile_mask_union": True, "tile_mask_union_beyond_tile_only": False},  # pôvodné
    "tile_union_beyond": {"tile_mask_union": True, "tile_mask_union_beyond_tile_only": True},
}

# Varianty celého reťazca: (variant inferencie, prepisy post-processingu).
VARIANTS: dict[str, tuple[str, dict]] = {
    # nový základ od 26.10.2026 (merge_touching zapnuté)
    "mt": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": False}),
    "mt_tile_union": ("tile_union", {"merge_touching": True, "merge_touching_rescue_low_conf": False}),
    "mt_tile_beyond": ("tile_union_beyond", {"merge_touching": True, "merge_touching_rescue_low_conf": False}),
    "mt_rescue": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": True,
                             "merge_touching_rescue_max_overlap": None,
                             "merge_touching_rescue_min_confidence": 0.0}),
    # v2 (26.10.2026): záchrana len pre úlomky s istotou >= 0.08, ktoré z väčšej časti neležia v kotve
    "mt_rescue_v2": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": True,
                                "merge_touching_rescue_max_overlap": 0.5,
                                "merge_touching_rescue_min_confidence": 0.08}),
    "mt_v2_both": ("tile_union_beyond", {"merge_touching": True, "merge_touching_rescue_low_conf": True,
                                         "merge_touching_rescue_max_overlap": 0.5,
                                         "merge_touching_rescue_min_confidence": 0.08}),
    "mt_fill_holes": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": False,
                                 "fill_mask_holes": True}),
    "baseline": ("normal", {"merge_touching": False, "merge_touching_rescue_low_conf": False}),
    "merge_touching": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": False}),
    "tile_union": ("tile_union", {"merge_touching": False}),
    "both": ("tile_union", {"merge_touching": True, "merge_touching_rescue_low_conf": False}),
    # prísnejšia kotva pre výnimku z filtra kamienkov (istota >= 0.30 namiesto 0.12)
    "merge_touching_a30": ("normal", {"merge_touching": True, "merge_touching_anchor_min_confidence": 0.30}),
    "both_a30": ("tile_union", {"merge_touching": True, "merge_touching_anchor_min_confidence": 0.30}),
    # aj úlomky vyradené v kroku 1 (plocha + istota) sa pripoja k dotýkajúcemu sa istému objektu
    "merge_touching_rescue": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": True,
                                         "merge_touching_rescue_max_overlap": None,
                                         "merge_touching_rescue_min_confidence": 0.0}),
    "merge_touching_rescue_a30": ("normal", {"merge_touching": True, "merge_touching_rescue_low_conf": True,
                                             "merge_touching_rescue_max_overlap": None,
                                             "merge_touching_rescue_min_confidence": 0.0,
                                             "merge_touching_anchor_min_confidence": 0.30}),
}


# ----------------------------------------------------------------------------
# Keš surových predikcií
# ----------------------------------------------------------------------------

def _compact(result: _SimpleResult) -> dict:
    masks = result.masks.data
    crops = []
    for m in masks:
        rows = np.flatnonzero(m.any(axis=1))
        cols = np.flatnonzero(m.any(axis=0))
        if rows.size:
            r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
            crops.append((r0, c0, np.packbits(m[r0:r1, c0:c1], axis=None), (r1 - r0, c1 - c0)))
        else:
            crops.append((0, 0, np.packbits(np.zeros(0, bool)), (0, 0)))
    return {
        "shape": tuple(int(v) for v in masks.shape[1:]),
        "boxes": result.boxes.xyxy.astype(np.float32),
        "conf": result.boxes.conf.astype(np.float32),
        "cls": result.boxes.cls.astype(np.float32),
        "crops": crops,
    }


def _expand(packed: dict) -> _SimpleResult:
    h, w = packed["shape"]
    n = len(packed["crops"])
    masks = np.zeros((n, h, w), dtype=bool)
    for i, (y, x, bits, (ch, cw)) in enumerate(packed["crops"]):
        if ch and cw:
            masks[i, y : y + ch, x : x + cw] = np.unpackbits(bits, count=ch * cw).reshape(ch, cw).astype(bool)
    return _SimpleResult(
        _SimpleBoxes(packed["boxes"].copy(), packed["conf"].copy(), packed["cls"].copy()),
        _SimpleMasks(masks),
    )


def _cache_key(pair_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in pair_id)


class _LazyModel:
    """YOLO sa načíta až vtedy, keď niektorá keš chýba."""

    def __init__(self, weights: Path) -> None:
        self._weights = weights
        self._model = None

    def predict(self, *args, **kwargs):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self._weights))
        return self._model.predict(*args, **kwargs)


def _load_tile_detections(model, image: np.ndarray, pair_id: str, cfg: dict,
                          cache_dir: Path, device: str) -> dict:
    """Detekcie všetkých dlaždíc pred NMS (keš `tiles/`); NMS a zjednotenie sa robia až potom."""
    path = cache_dir / "tiles" / f"{_cache_key(pair_id)}.pkl"
    if path.exists():
        with path.open("rb") as handle:
            packed = pickle.load(handle)
        packed["masks"] = [
            (y, x, np.unpackbits(bits, count=ch * cw).reshape(ch, cw).astype(bool))
            for y, x, bits, (ch, cw) in packed["masks"]
        ]
        return packed
    if model is None:
        raise RuntimeError(f"chýba keš {path} a model nie je načítaný")
    det, tiles = collect_tile_detections(model, image, device, None, cfg)
    print(f"    [tiles] {pair_id}: {det['boxes'].shape[0]} detekcií pred NMS, {tiles} dlaždíc", flush=True)
    packed = dict(det)
    packed["masks"] = [(y, x, np.packbits(m, axis=None), m.shape) for y, x, m in det["masks"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(packed, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return det


def load_raw(model, image: np.ndarray, pair_id: str, pv_name: str, cfg: dict,
             cache_dir: Path, device: str) -> _SimpleResult:
    # Dlaždicové snímky: z keše detekcií pred NMS, variant inferencie = len iné NMS/zjednotenie.
    if _should_use_tiling(image, cfg) and not cfg.get("small_image_upscale", False):
        return finalize_tiled(_load_tile_detections(model, image, pair_id, cfg, cache_dir, device), cfg)
    pv_name = "normal"  # bez dlaždíc sa varianty inferencie nelíšia
    path = cache_dir / pv_name / f"{_cache_key(pair_id)}.pkl"
    if path.exists():
        with path.open("rb") as handle:
            return _expand(pickle.load(handle))
    if model is None:
        raise RuntimeError(f"chýba keš {path} a model nie je načítaný")
    raw, ms, tiles = run_predict(model, image, device, None, cfg)
    print(f"    [{pv_name}] {pair_id}: {raw.boxes.xyxy.shape[0]} surových, {tiles} dlaždíc, {ms:.0f} ms", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(_compact(raw), handle, protocol=pickle.HIGHEST_PROTOCOL)
    return raw


# ----------------------------------------------------------------------------
# GT a skórovanie
# ----------------------------------------------------------------------------

def load_gt(mask_path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask.ndim == 3:  # ultralytics nahrádza cv2.imread a pridáva kanálovú os
        mask = mask[..., 0]
    h, w = shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def gt_components(gt: np.ndarray, min_area: int = GT_MIN_COMPONENT_PX) -> list[np.ndarray]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8))
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                    cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        out.append((y, x, labels[y : y + h, x : x + w] == i))
    return out


def instance_masks_at(result: _SimpleResult, shape: tuple[int, int]) -> np.ndarray:
    """Masky inštancií v rozlíšení GT (post-processing môže bežať zmenšene, rozpočet pamäte)."""
    data = result.masks.data
    if data.shape[0] == 0 or data.shape[1:] == tuple(shape):
        return data
    h, w = shape
    return np.stack([
        cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) for m in data
    ])


def score(inst: np.ndarray, gt: np.ndarray, comps) -> dict:
    pred = np.any(inst, axis=0) if inst.shape[0] else np.zeros(gt.shape, bool)
    inter = int(np.count_nonzero(pred & gt))
    p, g = int(np.count_nonzero(pred)), int(np.count_nonzero(gt))
    union = p + g - inter
    covers = []
    for y, x, comp in comps:
        window = pred[y : y + comp.shape[0], x : x + comp.shape[1]]
        covers.append(float(np.count_nonzero(window & comp)) / float(np.count_nonzero(comp)))
    fp = 0
    for m in inst:
        a = int(np.count_nonzero(m))
        if a and np.count_nonzero(m & gt) / a < 0.10:
            fp += 1
    return {
        "iou": inter / union if union else 0.0,
        "prec": inter / p if p else 0.0,
        "rec": inter / g if g else 0.0,
        "obj": len(comps),
        "hit30": sum(c >= 0.30 for c in covers),
        "hit90": sum(c >= 0.90 for c in covers),
        "fp": fp,
        "inst": int(inst.shape[0]),
        "pred_px": p,
    }


# ----------------------------------------------------------------------------
# Prekryvné obrázky pred/po
# ----------------------------------------------------------------------------

def render_overlay(image: np.ndarray, gt: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                   title_a: str, title_b: str, max_side: int = 1400) -> np.ndarray:
    """Dva panely vedľa seba: vľavo `pred_a`, vpravo `pred_b`.

    modrá výplň = predikcia; žltá = pixely, ktoré pridal variant (len pravý panel);
    purpurová = pixely, ktoré variant odobral; zelený obrys = GT.
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))

    def _small(mask):
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)

    base = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gt_s, a_s, b_s = _small(gt), _small(pred_a), _small(pred_b)
    contours, _ = cv2.findContours(gt_s.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, int(round(size[0] / 600)))

    def _panel(mask, added=None, removed=None, title=""):
        out = base.copy()
        tint = out.copy()
        tint[mask] = (255, 120, 0)
        if added is not None:
            tint[added] = (0, 230, 255)
        if removed is not None:
            tint[removed] = (255, 0, 255)
        out = cv2.addWeighted(tint, 0.5, out, 0.5, 0)
        if added is not None:
            add_c, _ = cv2.findContours(added.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, add_c, -1, (0, 230, 255), thickness)
        cv2.drawContours(out, contours, -1, (0, 220, 0), thickness)
        cv2.rectangle(out, (0, 0), (size[0], 40), (0, 0, 0), -1)
        cv2.putText(out, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    left = _panel(a_s, title=title_a)
    right = _panel(b_s, added=b_s & ~a_s, removed=a_s & ~b_s, title=title_b)
    gap = np.full((size[1], 8, 3), 255, dtype=np.uint8)
    return np.hstack([left, gap, right])


# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--pairs", nargs="+", default=None,
                        help="len tieto pair_id (napr. na obrázky); súhrn sa potom zapíše do sweep_subset.json")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--overlays", type=int, default=0,
                        help="koľko scén s najväčšou zmenou uložiť ako obrázok pred/po (-1 = všetky zmenené)")
    parser.add_argument("--overlay-variant", default="both", choices=list(VARIANTS))
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="koreň keše (predvolene <out-dir>/cache, resp. results/mask_fragments/cache)")
    parser.add_argument("--out-name", default=None, help="názov súhrnného JSON (predvolene sweep.json)")
    parser.add_argument("--overlay-dir", type=Path, default=None, help="kam uložiť obrázky (predvolene --out-dir)")
    args = parser.parse_args()

    pairs, _ = discover_pairs(args.dataset_root)
    if args.pairs:
        pairs = [p for p in pairs if str(p["pair_id"]) in set(args.pairs)]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    cache_dir = (args.cache_dir or (DEFAULT_OUT / "cache")) / args.weights.stem
    print(f"párov: {len(pairs)}   váhy: {args.weights}   keš: {cache_dir}", flush=True)

    needed_pv = sorted({VARIANTS[v][0] for v in args.variants} | ({VARIANTS[args.overlay_variant][0], "normal"} if args.overlays else set()))
    model = _LazyModel(args.weights)  # model sa načíta až pri prvej chýbajúcej keši

    per_pair: dict[str, dict[str, dict]] = {v: {} for v in args.variants}
    for index, pair in enumerate(pairs, start=1):
        pair_id = str(pair["pair_id"])
        image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        gt = load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
        comps = gt_components(gt)
        raws = {}
        for pv in needed_pv:
            cfg = get_effective_config(None)
            cfg.update(PREDICT_VARIANTS[pv])
            raws[pv] = load_raw(model, image, pair_id, pv, cfg, cache_dir, args.device)
        for name in args.variants:
            pv, overrides = VARIANTS[name]
            cfg = get_effective_config(None)
            cfg.update(PREDICT_VARIANTS[pv])
            cfg.update(overrides)
            raw = raws[pv]
            res = InstancePostprocessor(cfg).run(
                _SimpleResult(_SimpleBoxes(raw.boxes.xyxy.copy(), raw.boxes.conf.copy(), raw.boxes.cls.copy()),
                              _SimpleMasks(raw.masks.data.copy())),
                image.shape[:2], image=image,
            )
            per_pair[name][pair_id] = score(instance_masks_at(res, gt.shape), gt, comps)
        b = per_pair[args.variants[0]][pair_id]
        print(f"  [{index}/{len(pairs)}] {pair_id:>14}  IoU={b['iou']:.3f}  obj={b['obj']}", flush=True)

    # --- súhrn ---
    try:
        from scipy.stats import wilcoxon
    except ImportError:  # pragma: no cover
        wilcoxon = None
    base_name = args.variants[0]
    ids = list(per_pair[base_name])
    header = (f"{'variant':<20} {'IoU':>7} {'prec':>6} {'rec':>6} {'hit30':>9} {'hit90':>9} "
              f"{'fp':>5} {'inst':>6} {'lepšie/horšie':>13} {'p (Wilc.)':>9}")
    print("\n" + header + "\n" + "-" * len(header))
    summary = {}
    base_iou = np.array([per_pair[base_name][p]["iou"] for p in ids])
    for name in args.variants:
        rows = [per_pair[name][p] for p in ids]
        iou = np.array([r["iou"] for r in rows])
        obj = sum(r["obj"] for r in rows)
        diff = iou - base_iou
        better, worse = int((diff > 1e-4).sum()), int((diff < -1e-4).sum())
        p_value = float("nan")
        if wilcoxon is not None and name != base_name and np.any(diff != 0):
            p_value = float(wilcoxon(diff, zero_method="zsplit").pvalue)
        summary[name] = {
            "iou": float(iou.mean()),
            "prec": float(np.mean([r["prec"] for r in rows])),
            "rec": float(np.mean([r["rec"] for r in rows])),
            "obj": obj,
            "hit30": sum(r["hit30"] for r in rows),
            "hit90": sum(r["hit90"] for r in rows),
            "fp": sum(r["fp"] for r in rows),
            "inst": sum(r["inst"] for r in rows),
            "better": better, "worse": worse, "p_wilcoxon": p_value,
        }
        s = summary[name]
        print(f"{name:<20} {s['iou']:>7.4f} {s['prec']:>6.3f} {s['rec']:>6.3f} "
              f"{s['hit30']:>4}/{obj:<4} {s['hit90']:>4}/{obj:<4} {s['fp']:>5} {s['inst']:>6} "
              f"{better:>6}/{worse:<6} {p_value:>9.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / (args.out_name or ("sweep_subset.json" if args.pairs or args.max_pairs else "sweep.json"))
    out_json.write_text(json.dumps({"weights": str(args.weights), "pairs": len(ids), "summary": summary,
                                    "per_pair": per_pair}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapísané: {out_json}")

    # --- prekryvné obrázky pre scény s najväčšou zmenou ---
    if args.overlays:
        ov = args.overlay_variant
        ov_pv, ov_overrides = VARIANTS[ov]

        if ov not in per_pair:
            raise SystemExit(f"variant {ov} nebol v --variants")

        def _change(pid):
            a, b = per_pair[base_name][pid], per_pair[ov][pid]
            return (abs(b["hit90"] - a["hit90"]) + abs(b["hit30"] - a["hit30"])) + abs(b["iou"] - a["iou"]) * 10

        if args.overlays < 0:  # všetky zmenené scény
            chosen = [pid for pid in ids if _change(pid) > 1e-3
                      or per_pair[base_name][pid]["fp"] != per_pair[ov][pid]["fp"]]
        else:
            chosen = sorted(ids, key=_change, reverse=True)[: args.overlays]
        by_id = {str(p["pair_id"]): p for p in pairs}
        for pid in chosen:
            pair = by_id[pid]
            image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
            gt = load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
            unions = []
            for pv, overrides in (VARIANTS[base_name], (ov_pv, ov_overrides)):
                cfg = get_effective_config(None)
                cfg.update(PREDICT_VARIANTS[pv])
                cfg.update(overrides)
                raw = load_raw(model, image, pid, pv, cfg, cache_dir, args.device)
                res = InstancePostprocessor(cfg).run(raw, image.shape[:2], image=image)
                inst = instance_masks_at(res, gt.shape)
                unions.append(np.any(inst, axis=0) if inst.shape[0] else np.zeros(gt.shape, bool))
            a, b = per_pair[base_name][pid], per_pair[ov][pid]
            panel = render_overlay(
                image, gt, unions[0], unions[1],
                f"{base_name}: IoU {a['iou']:.3f}, >=90% {a['hit90']}/{a['obj']}, fp {a['fp']}",
                f"{ov}: IoU {b['iou']:.3f}, >=90% {b['hit90']}/{b['obj']}, fp {b['fp']}",
            )
            ov_dir = args.overlay_dir or args.out_dir
            ov_dir.mkdir(parents=True, exist_ok=True)
            out = ov_dir / f"{_cache_key(pid)}_{base_name}_vs_{ov}.jpg"
            cv2.imwrite(str(out), panel, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"  obrázok: {out}")


if __name__ == "__main__":
    main()
