"""Pokus P41-RTDETR: RT-DETR-l proti YOLO26-seg (p16) na MALOM odpade, krížová validácia po scénach.

Prečo
-----
Literatúra (RoLID-11K) uvádza, že transformerové detektory (RT-DETR, DINO) na drobnom odpade
pri ceste prekonávajú YOLO o ~25 bodov AP50. Naše zlyhanie je presne tento prípad: drobné
ohorky v tráve (scény 43, 45, 19, 40, 47). Skript meria oba modely rovnakým spôsobom na tých
istých foldoch (`results/cv/folds.json`), vždy len na scénach, ktoré model foldu nevidel.

Metriky (všetko v plnom rozlíšení snímky, inferencia po dlaždiciach ako v produkcii)
-------------------------------------------------------------------------------------
(a) Záchyt objektov GT podľa veľkosti. Objekt = súvislý komponent ručnej masky (8-susednosť,
    komponenty < 50 px sa ignorujú — rovnaký prah ako pri tvorbe tréningových štítkov).
    Koše: < 1000 px, 1000–5000 px, > 5000 px plochy v plnom rozlíšení.
    Objekt je nájdený, ak zjednotenie predikovaných boxov pokryje >= 50 % jeho pixelov;
    započítajú sa len boxy, ktoré zasahujú do jeho ohraničenia a nie sú väčšie ako
    4 × max(plocha ohraničenia, 400 px) — veľký box cez celú kopu drobný objekt „nenájde“.
    Pre produkčný YOLO26 sa navyše uvádza maskové kritérium z `tools/recall_by_size.py`
    (pokrytie >= 30 % pixelov zjednotenou maskou).
(b) Falošné boxy na fotografiu „po“ poctivých upratovaní: populácia ako pri verdikte
    (`tools/hybrid_population.py`: bez generovaných a s „pred“ zhodných „po“). Každý box na
    „po“ sa ráta ako falošný — horný odhad, lebo zvyšky odpadu na „po“ nie sú anotované.
(c) Box AP50 na dlaždiciach odložených scén: tie isté dlaždice 1280 a štítky ako pri tréningu
    (`tools/build_custom_yolo_dataset.py --tiles`, prázdne dlaždice 15 %), `model.val()`.

Dve dráhy predikcie
-------------------
  raw   — rovnaká pre oba modely: dlaždice 1280 / prekrytie 0.30 (mriežka z inference.py),
          istota >= 0.05, NMS medzi dlaždicami 0.55; z kriviek (záchyt, FP na „po“) sa potom
          porovnáva pri ROVNAKOM počte falošných boxov na „po“ (férové porovnanie detektorov);
  prod  — len YOLO26: produkčný `run_predict` + `InstancePostprocessor` z launcher/ (len čítanie),
          filtre ako v P27 (YOLO26_HUGE_FILTER=0, YOLO26_LARGE_BLOB_FILTERS=0).

Použitie
--------
    # YOLO26 foldy (zdravé behy P27: fold 0 sid 1, fold 1 sid 2, ostatné sid 0)
    python tools/exp_rtdetr_small.py run --arch yolo26 --tag yolo26_p16 \
        --weights weights/cluster_all/p27_cv_fold{k}_p16full_s{seed}_best.pt --seeds 1 2 0 0 0
    # RT-DETR foldy (po tréningu jobs/p41_rtdetr_cv.sh)
    python tools/exp_rtdetr_small.py run --arch rtdetr --tag rtdetr_l \
        --weights weights/p41_rtdetr_fold{k}_s{seed}_best.pt
    # porovnanie (tabuľky do konzoly + summary.json)
    python tools/exp_rtdetr_small.py summary --runs results/exp_rtdetr/yolo26_p16 results/exp_rtdetr/rtdetr_l
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Filtre postprocesu presne ako v P27 (sú to aj predvolené hodnoty, tu len pre istotu).
os.environ.setdefault("YOLO26_HUGE_FILTER", "0")
os.environ.setdefault("YOLO26_LARGE_BLOB_FILTERS", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))
sys.path.insert(0, str(_PROJEKT / "tools"))

from extract_method_metrics import DEFAULT_DATASET_ROOT, discover_pairs  # noqa: E402
from hybrid_population import excluded_ids, load_derived  # noqa: E402

FOLDS_JSON = _PROJEKT / "results" / "cv" / "folds.json"
OUT_ROOT = _PROJEKT / "results" / "exp_rtdetr"
TILES_ROOT = _PROJEKT / "datasets" / "exp_rtdetr" / "heldout_tiles"

BINS = (("<1000", 0, 1000), ("1000-5000", 1000, 5000), (">5000", 5000, 10 ** 12))
MIN_COMPONENT_PX = 50
BOX_COVER = 0.5          # podiel pixelov objektu pokrytý boxmi
BOX_MAX_RATIO = 4.0      # box najviac 4× väčší ako ohraničenie objektu
BOX_MIN_REF_AREA = 400   # ... ale ohraničenie sa ráta aspoň ako 20 × 20 px
MASK_COVER = 0.3         # kritérium z recall_by_size.py
CONF_FLOOR = 0.05
FP_TARGETS = (0.5, 1.0, 2.0, 5.0)
FOCUS_SCENES = ("43", "45", "19", "40", "47")


# ---------------------------------------------------------------------------
# Dáta
# ---------------------------------------------------------------------------

def _folder(pair_id: str) -> str:
    return pair_id.split("#", 1)[0]


def load_folds() -> list[list[str]]:
    data = json.loads(FOLDS_JSON.read_text(encoding="utf-8"))
    return [f["folders"] for f in sorted(data["folds"], key=lambda f: f["fold"])]


def honest_after_ids() -> tuple[set[str], str]:
    """Id párov (bez „clean_“), ktorých „po“ je skutočná fotografia upratanej scény."""
    derived = load_derived()
    if not derived:
        return set(), "POZOR: chýba results/conformal/derived_afters.json — „po“ sa nefiltrujú"
    identical, generated = excluded_ids(derived)
    bad = {k[len("clean_"):] for k in identical | generated if k.startswith("clean_")}
    return bad, f"vyradené „po“ (generované / zhodné s „pred“): {sorted(bad)}"


def gt_components(mask_path: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(labels, stats) komponentov GT masky v rozlíšení snímky."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"neprečítaná maska {mask_path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    return labels, stats


def size_bin(area: int) -> str:
    return next(name for name, lo, hi in BINS if lo <= area < hi)


# ---------------------------------------------------------------------------
# Predikcia
# ---------------------------------------------------------------------------

def load_model(arch: str, weights: str):
    if arch == "rtdetr":
        from ultralytics import RTDETR
        return RTDETR(weights)
    from ultralytics import YOLO
    return YOLO(weights, task="segment")


def raw_tiled_boxes(model, image: np.ndarray, cfg: dict, device: str, half: bool) -> np.ndarray:
    """Spoločná dráha pre oba modely: dlaždice ako inference.py, NMS medzi dlaždicami.

    Vracia pole [N, 5] (x0, y0, x1, y1, istota) v súradniciach snímky.
    """
    from method_scripts.yolo26_seg.inference import _build_tile_starts, _nms, _should_use_tiling

    h, w = image.shape[:2]
    common = dict(device=device, conf=CONF_FLOOR, iou=float(cfg["iou_threshold"]),
                  max_det=int(cfg["max_det"]), half=half, verbose=False)
    if not _should_use_tiling(image, cfg):
        res = model.predict(source=image, imgsz=int(cfg["image_size"]), **common)[0]
        b = res.boxes
        return np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]]).astype(np.float32)

    tile = int(cfg["tile_size"])
    stride = max(32, tile - int(tile * float(cfg["tile_overlap_ratio"])))
    tiles = [(y0, x0, min(h, y0 + tile), min(w, x0 + tile))
             for y0 in _build_tile_starts(h, tile, stride) for x0 in _build_tile_starts(w, tile, stride)]
    batch = max(1, int(cfg.get("tile_batch_size", 4)))
    out = []
    for i in range(0, len(tiles), batch):
        group = tiles[i:i + batch]
        padded = []
        for y0, x0, y1, x1 in group:
            crop = image[y0:y1, x0:x1]
            if crop.shape[0] < tile or crop.shape[1] < tile:  # nulové doplnenie ako v produkcii
                pad = np.zeros((tile, tile, 3), dtype=image.dtype)
                pad[:crop.shape[0], :crop.shape[1]] = crop
                crop = pad
            padded.append(crop)
        results = model.predict(source=padded, imgsz=int(cfg["tile_predict_image_size"]), **common)
        for (y0, x0, y1, x1), res in zip(group, results):
            xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            conf = res.boxes.conf.cpu().numpy().astype(np.float32)
            if not len(conf):
                continue
            xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]] + x0, 0, x1 - 1)
            xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]] + y0, 0, y1 - 1)
            ok = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
            out.append(np.hstack([xyxy[ok], conf[ok, None]]))
    if not out:
        return np.zeros((0, 5), np.float32)
    det = np.vstack(out)
    keep = _nms(det[:, :4].copy(), det[:, 4].copy(), float(cfg.get("tile_nms_iou", 0.55)))
    det = det[keep]
    return det[np.argsort(-det[:, 4])][: int(cfg["max_det"])]


def prod_yolo(model, image: np.ndarray, cfg: dict, device: str):
    """Produkčná dráha YOLO26 (run_predict + InstancePostprocessor), presne ako runner._run_predict."""
    from method_scripts.yolo26_seg.inference import run_predict
    from method_scripts.yolo26_seg.postprocess import InstancePostprocessor

    result, _, _ = run_predict(model, image, device, None, cfg)
    result = InstancePostprocessor(cfg).run(result, image.shape[:2], image=image)
    boxes = np.hstack([result.boxes.xyxy, result.boxes.conf[:, None]]).astype(np.float32) \
        if len(result.boxes.conf) else np.zeros((0, 5), np.float32)
    masks = result.masks.data
    union = masks.any(axis=0) if len(masks) else np.zeros(image.shape[:2], bool)
    if union.shape != image.shape[:2]:  # postproces mohol bežať v zmenšenom rozlíšení
        union = cv2.resize(union.astype(np.uint8), (image.shape[1], image.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
    return boxes, union


def with_oom_retry(fn, *args, tries: int = 6, wait_s: int = 60):
    """GPU je zdieľaná s inými pokusmi: pri nedostatku pamäte počkať a skúsiť znova."""
    import torch
    for attempt in range(tries):
        try:
            return fn(*args)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            if "out of memory" not in str(exc).lower() or attempt + 1 == tries:
                raise
            torch.cuda.empty_cache()
            print(f"  OOM, čakám {wait_s} s (pokus {attempt + 1}/{tries})", flush=True)
            time.sleep(wait_s)


# ---------------------------------------------------------------------------
# Párovanie objektov a boxov
# ---------------------------------------------------------------------------

def component_score(labels: np.ndarray, idx: int, stat: np.ndarray, boxes: np.ndarray) -> float:
    """Najvyššia istota t, pri ktorej boxy s istotou >= t pokryjú >= BOX_COVER objektu; 0 = nikdy."""
    x, y, bw, bh, area = (int(v) for v in stat)
    ref = BOX_MAX_RATIO * max(bw * bh, BOX_MIN_REF_AREA)
    if not len(boxes):
        return 0.0
    bx = boxes
    hit = (bx[:, 0] < x + bw) & (bx[:, 2] >= x) & (bx[:, 1] < y + bh) & (bx[:, 3] >= y)
    hit &= (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) <= ref
    cand = bx[hit]
    if not len(cand):
        return 0.0
    obj = labels[y:y + bh, x:x + bw] == idx
    covered = np.zeros_like(obj)
    for b in cand[np.argsort(-cand[:, 4])]:
        c0, c1 = max(0, int(np.floor(b[0])) - x), min(bw, int(np.ceil(b[2])) - x + 1)
        r0, r1 = max(0, int(np.floor(b[1])) - y), min(bh, int(np.ceil(b[3])) - y + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        covered[r0:r1, c0:c1] = True
        if (covered & obj).sum() >= BOX_COVER * area:
            return float(b[4])
    return 0.0


# ---------------------------------------------------------------------------
# Beh jedného foldu
# ---------------------------------------------------------------------------

def run_fold(k: int, arch: str, weights: str, pairs: list[dict], held_out: list[str],
             bad_afters: set[str], device: str, half: bool, ap: bool, out_dir: Path) -> dict:
    from method_scripts.yolo26_seg.config import get_effective_config
    cfg = get_effective_config()
    model = load_model(arch, weights)
    fold_pairs = [p for p in pairs if _folder(str(p["pair_id"])) in held_out]
    print(f"=== fold {k}: {len(fold_pairs)} párov, váhy {weights}", flush=True)

    comps, afters, seen_after = [], [], set()
    t_start = time.perf_counter()
    for pair in fold_pairs:
        pid = str(pair["pair_id"])
        image = cv2.imread(pair["before_path"], cv2.IMREAD_COLOR)
        labels, stats = gt_components(pair["ground_truth_mask_path"], image.shape[:2])
        raw = with_oom_retry(raw_tiled_boxes, model, image, cfg, device, half)
        prod_boxes, prod_union = (with_oom_retry(prod_yolo, model, image, cfg, device)
                                  if arch == "yolo26" else (None, None))
        for i in range(1, len(stats)):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < MIN_COMPONENT_PX:
                continue
            rec = {"pair": pid, "area": area, "bin": size_bin(area),
                   "bbox": [int(v) for v in stats[i, :4]],
                   "score_raw": round(component_score(labels, i, stats[i], raw), 4)}
            if prod_boxes is not None:
                x, y, bw, bh = rec["bbox"]
                obj = labels[y:y + bh, x:x + bw] == i
                rec["found_prod_box"] = component_score(labels, i, stats[i], prod_boxes) > 0
                rec["found_prod_mask"] = bool((prod_union[y:y + bh, x:x + bw] & obj).sum() >= MASK_COVER * area)
            comps.append(rec)
        n_small = sum(1 for c in comps if c["pair"] == pid and c["bin"] == "<1000")
        print(f"  {pid:>8} pred: {len(stats) - 1:>3} komponentov ({n_small} malých), "
              f"raw boxov {len(raw)}" + (f", prod {len(prod_boxes)}" if prod_boxes is not None else ""), flush=True)

        # „Po“ — každý priečinok/snímka raz, len poctivé upratovania.
        if pid in bad_afters or pair["after_path"] in seen_after:
            continue
        seen_after.add(pair["after_path"])
        after = cv2.imread(pair["after_path"], cv2.IMREAD_COLOR)
        raw_a = with_oom_retry(raw_tiled_boxes, model, after, cfg, device, half)
        rec = {"pair": pid, "raw_conf": [round(float(c), 4) for c in raw_a[:, 4]]}
        if arch == "yolo26":
            rec["prod_n"] = int(len(with_oom_retry(prod_yolo, model, after, cfg, device)[0]))
        afters.append(rec)
    seconds = time.perf_counter() - t_start

    ap_res = tile_ap50(k, model, held_out, device, half, out_dir) if ap else None
    result = {"fold": k, "arch": arch, "weights": str(weights), "held_out": held_out,
              "components": comps, "afters": afters, "ap": ap_res, "seconds": round(seconds, 1)}
    (out_dir / f"fold{k}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def tile_ap50(k: int, model, held_out: list[str], device: str, half: bool, out_dir: Path) -> dict | None:
    """Box AP50 na dlaždiciach odložených scén (zoznam obrázkov foldu, štítky z masiek)."""
    import yaml
    img_dir = TILES_ROOT / "images" / "val"
    if not img_dir.exists():
        print(f"  AP50 preskočené: chýba {img_dir} (postav: build_custom_yolo_dataset.py --tiles "
              f"--train 0 --val 1 --out-root {TILES_ROOT})")
        return None
    files = sorted(p for p in img_dir.glob("*.jpg") if any(p.name.startswith(f"{f}__") for f in held_out))
    # Vlastná kópia pre každý fold: Ultralytics píše cache štítkov vedľa nich (labels/val.cache)
    # a súbežné úlohy poľa by si ju navzájom prepisovali.
    import shutil
    root = TILES_ROOT / f"fold{k}"
    for sub in ("images/val", "labels/val"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for p in files:
        lbl = TILES_ROOT / "labels" / "val" / (p.stem + ".txt")
        if not (root / "images" / "val" / p.name).exists():
            shutil.copy2(p, root / "images" / "val" / p.name)
        if lbl.exists():
            shutil.copy2(lbl, root / "labels" / "val" / lbl.name)
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root.resolve()), "train": "images/val",
                                    "val": "images/val", "names": {0: "trash"}}, sort_keys=False),
                    encoding="utf-8")
    m = with_oom_retry(lambda: model.val(data=str(data), imgsz=1280, batch=4, half=half, device=device,
                                         conf=0.001, plots=False, verbose=False,
                                         project=str(out_dir / "val"), name=f"fold{k}", exist_ok=True))
    return {"tiles": len(files), "map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4)}


# ---------------------------------------------------------------------------
# Súhrn
# ---------------------------------------------------------------------------

def _recall(comps: list[dict], key, bin_name: str | None = None) -> tuple[int, int]:
    sel = [c for c in comps if bin_name is None or c["bin"] == bin_name]
    return sum(1 for c in sel if key(c)), len(sel)


def summarize_run(run_dir: Path) -> dict:
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("fold*.json"))]
    comps = [c for f in folds for c in f["components"]]
    afters = [a for f in folds for a in f["afters"]]
    n_after = max(1, len(afters))
    all_conf = np.array(sorted((c for a in afters for c in a["raw_conf"]), reverse=True))

    def fp_at(t: float) -> float:
        return float((all_conf >= t).sum()) / n_after

    def recall_row(found) -> dict:
        row = {}
        for name, _, _ in BINS:
            f, n = _recall(comps, found, name)
            row[name] = [f, n]
        f, n = _recall(comps, found)
        row["all"] = [f, n]
        return row

    def thr_for_fp(target: float) -> float:
        """Najnižší prah, pri ktorom FP na „po“ <= target (najvyšší záchyt v rozpočte)."""
        if not len(all_conf) or fp_at(CONF_FLOOR) <= target:
            return CONF_FLOOR
        allowed = int(np.floor(target * n_after))  # povolený počet boxov na všetkých „po“
        return float(all_conf[allowed]) + 1e-6 if allowed < len(all_conf) else CONF_FLOOR

    out = {"run": run_dir.name, "arch": folds[0]["arch"] if folds else "?",
           "folds": [f["fold"] for f in folds], "weights": [f["weights"] for f in folds],
           "n_afters": len(afters), "points": {}}
    for target in FP_TARGETS:
        t = thr_for_fp(target)
        out["points"][f"raw@FP{target:g}"] = {"thr": round(t, 4), "fp_per_after": round(fp_at(t), 3),
                                               **recall_row(lambda c, t=t: c["score_raw"] >= t)}
    for t in (0.12, 0.25):
        out["points"][f"raw@conf{t:g}"] = {"thr": t, "fp_per_after": round(fp_at(t), 3),
                                            **recall_row(lambda c, t=t: c["score_raw"] >= t)}
    if comps and "found_prod_box" in comps[0]:
        fp_prod = sum(a["prod_n"] for a in afters) / n_after
        out["points"]["prod_box"] = {"thr": None, "fp_per_after": round(fp_prod, 3),
                                     **recall_row(lambda c: c["found_prod_box"])}
        out["points"]["prod_mask"] = {"thr": None, "fp_per_after": round(fp_prod, 3),
                                      **recall_row(lambda c: c["found_prod_mask"])}
    out["ap"] = {f["fold"]: f["ap"] for f in folds}
    aps = [f["ap"]["map50"] for f in folds if f.get("ap")]
    out["ap_mean"] = round(float(np.mean(aps)), 4) if aps else None
    # Problémové scény: malé objekty pri prahu FP=1 na „po“ a v produkcii.
    t1 = out["points"]["raw@FP1"]["thr"]
    focus = {}
    for s in FOCUS_SCENES:
        sel = [c for c in comps if _folder(c["pair"]) == s and c["bin"] == "<1000"]
        focus[s] = {"small": len(sel), "raw@FP1": sum(c["score_raw"] >= t1 for c in sel)}
        if sel and "found_prod_box" in sel[0]:
            focus[s]["prod_box"] = sum(c["found_prod_box"] for c in sel)
            focus[s]["prod_mask"] = sum(c["found_prod_mask"] for c in sel)
    out["focus_small"] = focus
    out["seconds"] = sum(f["seconds"] for f in folds)
    return out


def print_summary(s: dict) -> None:
    print(f"\n### {s['run']} ({s['arch']}), foldy {s['folds']}, „po“ snímok: {s['n_afters']}")
    head = f"{'bod':<14} {'prah':>6} {'FP/po':>6} " + " ".join(f"{n:>15}" for n, _, _ in BINS) + f" {'spolu':>15}"
    print(head)
    print("-" * len(head))
    for name, p in s["points"].items():
        cells = []
        for key in [b[0] for b in BINS] + ["all"]:
            f, n = p[key]
            cells.append(f"{(f / n if n else 0):>6.3f} ({f:>3}/{n:<3})")
        thr = "—" if p["thr"] is None else f"{p['thr']:.3f}"
        print(f"{name:<14} {thr:>6} {p['fp_per_after']:>6.2f} " + " ".join(f"{c:>15}" for c in cells))
    print(f"box AP50 na dlaždiciach odložených scén: {s['ap']}  priemer {s['ap_mean']}")
    print(f"malé objekty v problémových scénach: {s['focus_small']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="predikcia a metriky pre foldy jedného modelu")
    r.add_argument("--arch", choices=("yolo26", "rtdetr"), required=True)
    r.add_argument("--tag", required=True, help="podpriečinok results/exp_rtdetr/<tag>")
    r.add_argument("--weights", required=True, help="vzor cesty s {k} (fold) a voliteľne {seed}")
    r.add_argument("--seeds", nargs="*", type=int, default=None, help="sid pre každý fold (predvolene 0)")
    r.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    r.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    r.add_argument("--device", default="0")
    r.add_argument("--no-half", action="store_true", help="raw dráha a val v FP32")
    r.add_argument("--no-ap", action="store_true", help="bez AP50 na dlaždiciach")
    r.add_argument("--resume", action="store_true", help="preskočiť foldy s hotovým fold<k>.json")
    r.add_argument("--max-pairs", type=int, default=None, help="len pre rýchly test")
    s = sub.add_parser("summary", help="súhrnné tabuľky pre jeden alebo viac behov")
    s.add_argument("--runs", nargs="+", type=Path, required=True)
    s.add_argument("--out", type=Path, default=OUT_ROOT / "summary.json")
    args = ap.parse_args()

    if args.cmd == "summary":
        sums = [summarize_run(p) for p in args.runs]
        for x in sums:
            print_summary(x)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sums, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nzapísané: {args.out}")
        return

    folds = load_folds()
    pairs, _ = discover_pairs(args.dataset_root)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    bad_afters, note = honest_after_ids()
    print(note)
    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or [0] * len(folds)
    for k in args.folds:
        if args.resume and (out_dir / f"fold{k}.json").exists():
            print(f"fold {k}: hotový, preskakujem")
            continue
        weights = str(_PROJEKT / args.weights.format(k=k, seed=seeds[k])) \
            if not Path(args.weights.format(k=k, seed=seeds[k])).is_absolute() \
            else args.weights.format(k=k, seed=seeds[k])
        run_fold(k, args.arch, weights, pairs, folds[k], bad_afters, args.device,
                 not args.no_half, not args.no_ap, out_dir)
    print_summary(summarize_run(out_dir))


if __name__ == "__main__":
    main()
