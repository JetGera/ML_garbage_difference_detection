"""Experiment: kvalita pseudo-značiek z modelov s otvoreným slovníkom na našich dátach.

Literatúra: YOLO naučené na pseudo-značkách veľkého modelu prekonalo ručné značky
(40.3 vs 34.0 mAP). Pred akýmkoľvek tréningom sa tu meria, aké dobré sú také značky
na NAŠICH fotografiách — GroundingDINO-tiny (textové prompty) + SAM-base (masky z boxov).

Všetky voľby (prompty, prahy, pravidlo záchrany, zdroje pre PART C) sú zapísané vopred
v `results/exp_pseudo/prereg.json` a v konštantách nižšie; výsledky ich nemenia.

  PART A  kvalita masiek na 55 anotovaných snímkach „pred“ (IoU, presnosť, úplnosť)
          proti nasadenému p16_full_s0 a krížovej validácii po scénach (0.611)
  PART B  objemný odpad: zachránila by druhá vetva upratovania, ktoré dnes zastaví brána
          dôkazov (clean_extra_57/59/63 a ďalšie), bez prepustenia podvrhov?
  PART C  pseudo-značky na neanotovaných snímkach -> dlaždice YOLO-seg rovnakým nástrojom
          ako naše dáta (tools/build_custom_yolo_dataset.build_tiled_dataset)

    python tools/exp_pseudo_labels.py part_a [--cached-only]   # --cached-only: len snímky už v cache
    python tools/exp_pseudo_labels.py part_b
    python tools/exp_pseudo_labels.py part_c       # potrebuje part_a.json (najlepšie nastavenie)
    python tools/exp_pseudo_labels.py compare_cv --new results/cv/scene_cv_p40_pseudo.json

Na klastri (jobs/p40_pseudo.sh) sa cesty prestavia prepínačmi --pairs-root, --dataset,
--signals, --stress, --out; cesty zo signálov sa skúšajú najprv tak, ako sú zapísané.

fp16 autocast, inference_mode, dávka 1, pri CUDA OOM sa čaká 60 s a skúša znova (zdieľaná GPU).
Výstupy detekcie sa ukladajú do cache (--cache), takže prerušený beh pokračuje.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

OUT = _PROJEKT / "results" / "exp_pseudo"
DATASET = _PROJEKT.parent / "Dataset"
SIGNALS = _PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
STRESS = _PROJEKT / "results" / "p49" / "stress_pairs.json"

# --- Vopred zapísané voľby (zhodné s prereg.json) ---------------------------------
GDINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam-vit-base"
PROMPTS = ["trash", "litter", "garbage", "plastic bottle", "plastic bag", "cigarette butt", "can",
           "cardboard", "rubbish pile", "furniture", "mattress", "tire", "carpet", "wooden board"]
BULKY = {"furniture", "mattress", "tire", "carpet", "wooden board", "rubbish pile"}
TEXT_THR = 0.25
BOX_FLOOR = 0.25                     # do cache sa ukladá všetko od tohto skóre
THRESHOLDS = [0.25, 0.35, 0.45]
BIG_BOX_FRAC = 0.50                  # filter veľkých boxov: zahodiť box s plochou > 50 % snímky
TILE, TILE_OVERLAP, TILE_MIN_SIDE = 1280, 0.30, 1600   # ako config.py nasadeného detektora
NMS_IOU = 0.5
FP_BOX_PREC = 0.2                    # box s presnosťou masky voči GT pod touto hodnotou = falošný
# PART B — pravidlo záchrany
RULE_T, RULE_AREA, RULE_RATIO = 0.35, 0.02, 0.30
GRID_T, GRID_AREA = [0.25, 0.35, 0.45], [0.005, 0.02, 0.05]

TEXT = ". ".join(PROMPTS) + "."


def settings():
    """6 vopred daných nastavení PART A: (prah, filter veľkých boxov)."""
    return [(t, big) for t in THRESHOLDS for big in (False, True)]


def setting_name(t: float, big: bool) -> str:
    return f"t{t:.2f}{'_big50' if big else ''}"


# --- GPU pomôcky ---------------------------------------------------------------------
def gpu_retry(fn, *a, **k):
    """Zdieľaná GPU: pri OOM uvoľniť, počkať 60 s a skúsiť znova (najviac 30-krát)."""
    import torch
    for attempt in range(30):
        try:
            return fn(*a, **k)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  CUDA OOM, čakám 60 s (pokus {attempt + 1})", flush=True)
            time.sleep(60)
    raise RuntimeError("CUDA OOM sa neuvoľnila ani po 30 pokusoch")


class Models:
    """GroundingDINO + SAM; načítajú sa raz za časť a uvoľnia sa v `close`."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  SamModel, SamProcessor)
        self.torch = torch
        self.device = device
        self.gp = AutoProcessor.from_pretrained(GDINO_ID)
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(device).eval()
        self.sp = SamProcessor.from_pretrained(SAM_ID)
        self.sm = SamModel.from_pretrained(SAM_ID).to(device).eval()

    def close(self):
        del self.gm, self.sm
        gc.collect()
        self.torch.cuda.empty_cache()

    # GroundingDINO na jednom výreze (RGB numpy) -> [(score, label, x0, y0, x1, y1)] v súradniciach výrezu
    def gdino(self, rgb: np.ndarray):
        from PIL import Image
        torch = self.torch
        im = Image.fromarray(rgb)

        def run():
            inputs = self.gp(images=im, text=TEXT, return_tensors="pt").to(self.device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                out = self.gm(**inputs)
            out.logits = out.logits.float()
            out.pred_boxes = out.pred_boxes.float()
            kw = dict(text_threshold=TEXT_THR, target_sizes=[im.size[::-1]])
            try:
                r = self.gp.post_process_grounded_object_detection(
                    out, inputs.input_ids, threshold=BOX_FLOOR, **kw)[0]
            except TypeError:  # staršie transformers (prostredie na klastri) volajú prah box_threshold
                r = self.gp.post_process_grounded_object_detection(
                    out, inputs.input_ids, box_threshold=BOX_FLOOR, **kw)[0]
            labels = r.get("text_labels", r.get("labels"))
            return [(float(s), str(lab), *map(float, b))
                    for s, lab, b in zip(r["scores"].tolist(), labels, r["boxes"].tolist())]
        return gpu_retry(run)

    # SAM na výreze s boxmi (súradnice výrezu) -> zoznam bool masiek veľkosti výrezu, orezaných na box
    def sam(self, rgb: np.ndarray, boxes: list[list[float]]):
        from PIL import Image
        torch = self.torch
        im = Image.fromarray(rgb)
        H, W = rgb.shape[:2]
        # kúsok po kúsku: post_process zväčšuje masky na plné rozlíšenie výrezu (float32)
        chunk = max(1, min(16, int(1.5e8 // (H * W * 4))))

        def embed():
            inputs = self.sp(images=im, return_tensors="pt").to(self.device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                emb = self.sm.get_image_embeddings(inputs["pixel_values"])
            return inputs, emb

        inputs, emb = gpu_retry(embed)
        masks = []
        for i in range(0, len(boxes), chunk):
            part = boxes[i:i + chunk]

            def run():
                bi = self.sp(images=im, input_boxes=[part], return_tensors="pt")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    o = self.sm(image_embeddings=emb, input_boxes=bi["input_boxes"].to(self.device),
                                multimask_output=False)
                # zväčšenie masiek na GPU (na CPU to bolo úzke hrdlo: 40-70 s na 12 Mpx snímku)
                m = self.sp.image_processor.post_process_masks(
                    o.pred_masks.float(), bi["original_sizes"], bi["reshaped_input_sizes"])[0]
                crops = []
                for j, b in enumerate(part):  # na CPU sa prenesie len výrez boxu
                    x0, y0 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
                    x1, y1 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
                    crops.append((x0, y0, x1, y1, m[j, 0, y0:y1, x0:x1].cpu().numpy().astype(bool)))
                del m, o
                return crops
            masks.extend(gpu_retry(run))
        del emb
        return masks


def canon_label(raw: str) -> str:
    """Štítok GDINO (môže byť zlúčený, napr. 'plastic bottle can') -> jeden z PROMPTS."""
    raw = raw.strip().lower()
    if raw in PROMPTS:
        return raw
    words = set(raw.split())
    best = max(PROMPTS, key=lambda p: (len(words & set(p.split())), -len(p)))
    return best if words & set(best.split()) else "unknown"


def tile_windows(h: int, w: int):
    """Okná dlaždíc presne ako tools/build_custom_yolo_dataset._iter_tiles (a inference.py)."""
    from build_custom_yolo_dataset import _iter_tiles
    return list(_iter_tiles(h, w, TILE, TILE_OVERLAP))


def read_rgb(path: Path) -> np.ndarray | None:
    # cv2.imread aplikuje EXIF orientáciu rovnako ako tools/eval_cv.py a tvorca dlaždíc
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detect_image(models: Models, path: Path) -> dict:
    """Celý snímok + dlaždice -> NMS -> SAM. Vracia boxy (v plných súradniciach) a masky (výrezy)."""
    import torch
    from torchvision.ops import nms
    rgb = read_rgb(path)
    if rgb is None:
        return {"error": "nečitateľný obrázok"}
    H, W = rgb.shape[:2]
    sources = {"full": (0, 0, H, W)}
    if max(H, W) >= TILE_MIN_SIDE:
        for (y0, x0, y1, x1) in tile_windows(H, W):
            sources[f"y{y0}_x{x0}"] = (y0, x0, y1, x1)
    cand = []  # (score, raw, canon, box_full, src, box_local)
    for key, (y0, x0, y1, x1) in sources.items():
        for s, raw, bx0, by0, bx1, by1 in models.gdino(rgb[y0:y1, x0:x1]):
            cand.append((s, raw, canon_label(raw), [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0], key,
                         [bx0, by0, bx1, by1]))
    if cand:
        keep = nms(torch.tensor([c[3] for c in cand], dtype=torch.float32),
                   torch.tensor([c[0] for c in cand], dtype=torch.float32), NMS_IOU).tolist()
        cand = [cand[i] for i in keep]
    boxes, crops = [], []
    by_src = defaultdict(list)
    for i, c in enumerate(cand):
        by_src[c[4]].append(i)
    out_masks: dict[int, tuple] = {}
    for key, idx in by_src.items():
        y0, x0, y1, x1 = sources[key]
        ms = models.sam(rgb[y0:y1, x0:x1], [cand[i][5] for i in idx])
        for i, (mx0, my0, mx1, my1, m) in zip(idx, ms):
            out_masks[i] = (mx0 + x0, my0 + y0, mx1 + x0, my1 + y0, m)
    for i, c in enumerate(cand):
        s, raw, lab, b, key, _ = c
        mx0, my0, mx1, my1, m = out_masks[i]
        boxes.append({"score": round(s, 4), "label": lab, "raw_label": raw, "src": key,
                      "box": [round(v, 1) for v in b],
                      "frac": round(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / (W * H), 6),
                      "mask_frac": round(float(m.sum()) / (W * H), 6)})
        crops.append((mx0, my0, mx1, my1, m))
    return {"size": [W, H], "n_passes": len(sources), "boxes": boxes, "crops": crops}


# --- Cache ---------------------------------------------------------------------------
def cache_key(path: Path) -> str:
    return hashlib.md5(str(Path(path).resolve()).encode("utf-8")).hexdigest()


def save_cache(cache: Path, path: Path, det: dict):
    cache.mkdir(parents=True, exist_ok=True)
    k = cache_key(path)
    arrays = {}
    for i, (x0, y0, x1, y1, m) in enumerate(det.get("crops", [])):
        arrays[f"m{i}"] = np.packbits(m, axis=None)
        det["boxes"][i]["crop"] = [x0, y0, x1, y1]
    if arrays:
        np.savez_compressed(cache / f"{k}.npz", **arrays)
    meta = {key: v for key, v in det.items() if key != "crops"}
    meta["path"] = str(path)
    (cache / f"{k}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_cache(cache: Path, path: Path) -> dict | None:
    k = cache_key(path)
    f = cache / f"{k}.json"
    if not f.exists():
        return None
    meta = json.loads(f.read_text(encoding="utf-8"))
    crops = []
    if meta.get("boxes"):
        z = np.load(cache / f"{k}.npz")
        for i, b in enumerate(meta["boxes"]):
            x0, y0, x1, y1 = b["crop"]
            n = (y1 - y0) * (x1 - x0)
            crops.append((x0, y0, x1, y1, np.unpackbits(z[f"m{i}"], count=n).reshape(y1 - y0, x1 - x0)
                          .astype(bool)))
    meta["crops"] = crops
    return meta


def run_detection(paths: list[Path], cache: Path, label: str):
    todo = [p for p in paths if load_cache_meta_exists(cache, p) is False]
    print(f"[{label}] snímok {len(paths)}, v cache {len(paths) - len(todo)}, zostáva {len(todo)}", flush=True)
    if not todo:
        return
    models = Models()
    try:
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            det = detect_image(models, p)
            save_cache(cache, p, det)
            nb = len(det.get("boxes", []))
            print(f"  [{i}/{len(todo)}] {p.parent.name}/{p.name}: {nb} boxov, "
                  f"{(time.time() - t0) / i:.1f} s/snímok", flush=True)
            models.torch.cuda.empty_cache()
    finally:
        models.close()


def load_cache_meta_exists(cache: Path, path: Path) -> bool:
    return (cache / f"{cache_key(path)}.json").exists()


def resolve(path: str) -> Path:
    """Cesta zo signálov -> súbor. Najprv tak, ako je zapísaná (klaster), potom mapovanie
    z tools/eval_removed_matching.local (lokálne; modul sa neimportuje, ťahá API server)."""
    p = Path(path)
    if p.exists():
        return p
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    for d in ("fakes_current", "fakes"):
        q = _PROJEKT / "results" / "eval_hybrid" / d / p.name
        if q.exists():
            return q
    return _PROJEKT / "results" / "eval_hybrid" / "fakes_current" / p.name


def metric_funcs():
    """IoU a načítanie GT presne ako tools/eval_cv.py (_pixel_metrics, _load_mask)."""
    try:
        from eval_cv import _load_mask, _pixel_metrics
        return _load_mask, _pixel_metrics
    except ImportError as exc:  # prostredie bez závislostí launcher/api: tá istá definícia
        print(f"  (eval_cv sa nedá importovať: {exc}; použije sa kópia definície)")

        def _load_mask(path, shape):
            m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if m is None:
                return None
            if m.shape[:2] != tuple(shape):
                m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            return m > 0

        def _pixel_metrics(gt, pred):
            inter = float(np.count_nonzero(gt & pred))
            gt_px, pred_px = float(np.count_nonzero(gt)), float(np.count_nonzero(pred))
            union = gt_px + pred_px - inter
            return {"iou": round(inter / union if union else 0.0, 4),
                    "precision": round(inter / pred_px if pred_px else 0.0, 4),
                    "recall": round(inter / gt_px if gt_px else 0.0, 4)}
        return _load_mask, _pixel_metrics


def union_mask(det: dict, t: float, big: bool, labels: set | None = None) -> np.ndarray:
    W, H = det["size"]
    out = np.zeros((H, W), bool)
    for b, (x0, y0, x1, y1, m) in zip(det["boxes"], det["crops"]):
        if b["score"] < t or (big and b["frac"] > BIG_BOX_FRAC):
            continue
        if labels is not None and b["label"] not in labels:
            continue
        out[y0:y1, x0:x1] |= m
    return out


# --- PART A --------------------------------------------------------------------------
def p16_reference():
    """Nasadený p16 (eval_p33_p16full0_new) a krížová validácia po scénach (P27/P33) po pároch.
    Na klastri tieto priečinky nemusia byť — porovnanie sa potom doplní lokálne (prázdne slovníky)."""
    def entries(root: Path) -> dict:
        files = sorted(root.rglob("metrics.json"), key=lambda p: p.stat().st_mtime) if root.exists() else []
        if not files:
            return {}
        f = files[-1]
        d = json.loads(f.read_text(encoding="utf-8"))
        return {str(e["pair_id"]): e["pixel_metrics"] for e in d["methods"][0]["entries"]
                if e.get("status") != "error" and e.get("pixel_metrics")}
    shipped = entries(_PROJEKT / "results" / "cv_eval" / "eval_p33_p16full0_new")
    folds = json.loads((_PROJEKT / "results" / "cv" / "folds.json").read_text(encoding="utf-8"))["folds"]
    cv = {}
    for fold in folds:
        e = entries(_PROJEKT / "results" / "p33" / f"eval_p33_p27f{fold['fold']}_new")
        for pid, pm in e.items():
            if pid.split("#", 1)[0] in set(fold["folders"]):
                cv[pid] = pm
    sp = _PROJEKT / "results" / "cv" / "scene_cv_p16.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    return shipped, cv, summary


def part_a(args):
    from extract_method_metrics import discover_pairs
    from recall_by_size import BINS
    _load_mask, _pixel_metrics = metric_funcs()  # rovnaká definícia IoU ako CV
    pairs, _ = discover_pairs(args.pairs_root) if args.pairs_root else discover_pairs()
    print(f"PART A: {len(pairs)} párov")
    paths = [Path(p["before_path"]) for p in pairs]
    if args.cached_only:
        pairs = [p for p in pairs if load_cache_meta_exists(args.cache, Path(p["before_path"]))]
        print(f"  --cached-only: vyhodnocuje sa len {len(pairs)} párov z cache (čiastočný výsledok)")
    else:
        run_detection(paths, args.cache, "A")
    shipped, cv, summary = p16_reference()

    per_pair = {}
    agg = {setting_name(t, b): defaultdict(list) for t, b in settings()}
    size_bins = {setting_name(t, b): {n: [0, 0] for n, _, _ in BINS} for t, b in settings()}
    box_stats = []  # pre analýzu zlyhaní: každý box s presnosťou voči GT
    for p in pairs:
        pid = str(p["pair_id"])
        det = load_cache(args.cache, Path(p["before_path"]))
        W, H = det["size"]
        gt = _load_mask(Path(p["ground_truth_mask_path"]), (H, W))
        ncc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
        row = {"n_boxes": len(det["boxes"]), "gt_frac": round(float(gt.mean()), 5)}
        for t, big in settings():
            name = setting_name(t, big)
            pred = union_mask(det, t, big)
            pm = _pixel_metrics(gt, pred)
            row[name] = {k: pm[k] for k in ("iou", "precision", "recall")}
            for k in ("iou", "precision", "recall"):
                agg[name][k].append(pm[k])
            covered = np.bincount(lab_cc[pred], minlength=ncc)  # pixely objektu pod pseudo-maskou
            for i in range(1, ncc):
                frac = st_cc[i, cv2.CC_STAT_AREA] / gt.size
                found = covered[i] / max(st_cc[i, cv2.CC_STAT_AREA], 1) >= 0.3  # ako recall_by_size --cover
                for bname, lo, hi in BINS:
                    if lo <= frac < hi:
                        size_bins[name][bname][0] += 1
                        size_bins[name][bname][1] += int(found)
                        break
        for b, (x0, y0, x1, y1, m) in zip(det["boxes"], det["crops"]):
            area = int(m.sum())
            inside = int((m & gt[y0:y1, x0:x1]).sum())
            box_stats.append({"pair": pid, "label": b["label"], "score": b["score"], "frac": b["frac"],
                              "mask_px": area, "mask_frac": b["mask_frac"],
                              "prec": round(inside / area, 4) if area else 0.0})
        row["p16_shipped"] = {k: shipped[pid][k] for k in ("iou", "precision", "recall")} if pid in shipped else None
        row["p16_cv"] = {k: cv[pid][k] for k in ("iou", "precision", "recall")} if pid in cv else None
        per_pair[pid] = row
        print(f"  {pid:>8}: " + " ".join(f"{setting_name(t, b)}={row[setting_name(t, b)]['iou']:.3f}"
                                         for t, b in settings())
              + f" | p16 cv {row['p16_cv'] and row['p16_cv']['iou']}", flush=True)

    table = {}
    for name, d in agg.items():
        table[name] = {k: round(statistics.mean(v), 4) for k, v in d.items()}
        table[name]["iou_median"] = round(statistics.median(d["iou"]), 4)
    for ref in ("p16_shipped", "p16_cv"):
        rows = [r[ref] for r in per_pair.values() if r[ref]]
        if not rows:
            continue
        table[ref] = {k: round(statistics.mean(x[k] for x in rows), 4) for k in ("iou", "precision", "recall")}
        table[ref]["iou_median"] = round(statistics.median(x["iou"] for x in rows), 4)
        table[ref]["n"] = len(rows)
    best = max((setting_name(t, b) for t, b in settings()), key=lambda n: table[n]["iou"])
    # párové porovnanie najlepšieho nastavenia s CV
    common = [pid for pid, r in per_pair.items() if r["p16_cv"]]
    diffs = [per_pair[pid][best]["iou"] - per_pair[pid]["p16_cv"]["iou"] for pid in common]
    try:
        from scipy.stats import wilcoxon
        wp = float(wilcoxon(diffs).pvalue) if len(diffs) > 5 else None
    except Exception:
        wp = None
    paired = {"n": len(common), "mean_diff_vs_cv": round(statistics.mean(diffs), 4) if diffs else None,
              "pseudo_better": sum(d > 0 for d in diffs), "wilcoxon_p": wp}
    # zjednotenie pseudo ∪ p16 sa nedá (masky p16 sa neukladali) — len poznámka v README

    # zlyhania pri najlepšom nastavení
    tb, bigb = next((t, b) for t, b in settings() if setting_name(t, b) == best)
    kept = [b for b in box_stats if b["score"] >= tb and not (bigb and b["frac"] > BIG_BOX_FRAC)]
    by_label = {}
    for lab in sorted({b["label"] for b in kept}):
        xs = [b for b in kept if b["label"] == lab]
        fp = [b for b in xs if b["prec"] < FP_BOX_PREC]
        by_label[lab] = {"boxes": len(xs), "fp_boxes": len(fp),
                         "fp_share": round(len(fp) / len(xs), 3),
                         "mean_prec": round(statistics.mean(b["prec"] for b in xs), 3),
                         "fp_mask_frac_sum": round(sum(b["mask_frac"] for b in fp), 4)}
    big_fp = sorted((b for b in kept if b["prec"] < FP_BOX_PREC), key=lambda b: -b["mask_frac"])[:15]
    worst = sorted(per_pair, key=lambda pid: per_pair[pid][best]["iou"])[:10]
    res = {"best_setting": best, "table": table, "paired_best_vs_cv": paired,
           "recall_by_size": size_bins, "fp_by_label_best": by_label, "largest_fp_boxes_best": big_fp,
           "worst_pairs_best": [(pid, per_pair[pid][best], per_pair[pid]["p16_cv"]) for pid in worst],
           "per_pair": per_pair, "cv_reference_summary": {k: summary.get(k) for k in ("n", "held_out", "shipped")},
           "n_pairs_evaluated": len(per_pair), "partial": bool(args.cached_only)}
    OUT.mkdir(parents=True, exist_ok=True)
    name = "part_a_partial.json" if args.cached_only else "part_a.json"
    (OUT / name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "part_a_boxes.json").write_text(json.dumps(box_stats, ensure_ascii=False), encoding="utf-8")
    if args.cached_only:
        print(json.dumps(table, indent=1))
        return
    viz_pairs(args, pairs, best, worst[:6] + sorted(per_pair, key=lambda pid: -per_pair[pid][best]["iou"])[:2])
    print(json.dumps(table, indent=1))
    print("najlepšie:", best, paired)


def viz_pairs(args, pairs, best, ids):
    """Prekrytie: zelená = GT, červená = pseudo, žltá = zhoda; boxy so štítkom."""
    _load_mask, _ = metric_funcs()
    t = float(best[1:5])
    big = best.endswith("big50")
    vdir = OUT / "viz"
    vdir.mkdir(parents=True, exist_ok=True)
    for p in pairs:
        pid = str(p["pair_id"])
        if pid not in ids:
            continue
        det = load_cache(args.cache, Path(p["before_path"]))
        W, H = det["size"]
        img = cv2.imread(p["before_path"], cv2.IMREAD_COLOR)
        gt = _load_mask(Path(p["ground_truth_mask_path"]), (H, W))
        pred = union_mask(det, t, big)
        ov = img.copy()
        ov[gt & ~pred] = (0, 200, 0)
        ov[pred & ~gt] = (0, 0, 230)
        ov[pred & gt] = (0, 230, 230)
        img = cv2.addWeighted(img, 0.5, ov, 0.5, 0)
        lw = max(2, W // 600)
        for b in det["boxes"]:
            if b["score"] < t or (big and b["frac"] > BIG_BOX_FRAC):
                continue
            x0, y0, x1, y1 = map(int, b["box"])
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 120, 0), lw)
            cv2.putText(img, f"{b['label']} {b['score']:.2f}", (x0, max(20, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, lw * 0.4, (255, 255, 255), lw)
        s = 1600 / max(W, H)
        if s < 1:
            img = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(vdir / f"A_{pid.replace('#', '_').replace(' ', '_')}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


# --- PART B --------------------------------------------------------------------------
def population():
    from hybrid_population import NEG_KINDS, photo_population
    recs = json.loads(SIGNALS.read_text(encoding="utf-8"))
    pop, _, _ = photo_population(recs)
    return [r for r in pop if r.get("signals") and not r.get("error")
            and (r["kind"] == "cleaned" or r["kind"] in NEG_KINDS)]


def bulky_area(det: dict, t: float) -> float:
    """Podiel snímky pokrytý zjednotením SAM masiek objemných tried so skóre >= t."""
    if not det or not det.get("boxes"):
        return 0.0
    m = union_mask(det, t, False, labels=BULKY)
    return float(m.mean())


def fires(det_b, det_a, t, area, ratio=RULE_RATIO) -> tuple[bool, float, float]:
    ab, aa = bulky_area(det_b, t), bulky_area(det_a, t)
    return (ab >= area and aa <= ratio * ab), ab, aa


def fused_with_bypass(sig: dict):
    """Fúzia s obídenou bránou dôkazov (rovnako ako tools/p49_bulky_check.rescue); launcher sa nemení."""
    import launcher.hybrid_fusion as hf
    orig = hf.before_evidence_credible
    hf.before_evidence_credible = lambda *a, **k: True
    try:
        return hf.fuse(sig)
    finally:
        hf.before_evidence_credible = orig


def part_b(args):
    from launcher.hybrid_fusion import fuse
    local = resolve
    pop = population()
    nneg = sum(r["kind"] != "cleaned" for r in pop)
    if (len(pop), nneg) != (123, 59):
        print(f"POZOR: populácia {len(pop)} / negatív {nneg} namiesto 123 / 59 "
              f"(chýba results/conformal/derived_afters.json alebo iné signály?)")
    stress = [tuple(x) for x in json.loads(STRESS.read_text(encoding="utf-8"))]
    paths = sorted({local(r[k]) for r in pop for k in ("before", "after")}
                   | {local(p) for s in stress for p in s[1:]}, key=str)
    print(f"PART B: dvojíc {len(pop)} (pozitív {sum(r['kind'] == 'cleaned' for r in pop)}), "
          f"záťažových {len(stress)}, snímok {len(paths)}")
    run_detection(paths, args.cache, "B")
    dets = {}

    def det(p):
        lp = local(p)
        if lp not in dets:
            dets[lp] = load_cache(args.cache, lp)
        return dets[lp]

    rows = []
    for r in pop:
        fr = fuse(r["signals"])
        f, ab, aa = fires(det(r["before"]), det(r["after"]), RULE_T, RULE_AREA)
        top = sorted((b for b in det(r["before"])["boxes"] if b["label"] in BULKY), key=lambda b: -b["score"])[:3]
        row = {"id": r["id"], "kind": r["kind"], "gate_stopped": fr.no_evidence, "verdict_now": fr.verdict,
               "bulky_before": round(ab, 4), "bulky_after": round(aa, 4), "rule_fires": f,
               "top_bulky_before": [(b["label"], b["score"], b["frac"]) for b in top]}
        if fr.no_evidence and f:
            row["verdict_bypass"] = fused_with_bypass(r["signals"]).verdict
        rows.append(row)

    def summarize(t, area):
        saved, still, admitted, neg_fire, pos_fire = [], [], [], [], 0
        for r in pop:
            fr = fuse(r["signals"])
            f = fires(det(r["before"]), det(r["after"]), t, area)[0]
            if r["kind"] == "cleaned":
                pos_fire += f
                if fr.no_evidence:
                    if f and fused_with_bypass(r["signals"]).verdict == "cleaned":
                        saved.append(r["id"])
                    else:
                        still.append(r["id"])
            else:
                if f:
                    neg_fire.append(r["id"])
                    if fr.no_evidence and fused_with_bypass(r["signals"]).verdict == "cleaned":
                        admitted.append(r["id"])
        st = [sid for sid, b, a in stress if fires(det(b), det(a), t, area)[0]]
        return {"t": t, "area": area, "rescued": saved, "not_rescued": still,
                "negatives_admitted_past_gate_and_cleaned": admitted,
                "negatives_rule_fires": neg_fire, "positives_rule_fires": pos_fire,
                "stress_fires": st, "stress_n": len(stress)}

    primary = summarize(RULE_T, RULE_AREA)
    grid = [summarize(t, a) for t in GRID_T for a in GRID_AREA]
    res = {"rule": {"t": RULE_T, "area": RULE_AREA, "ratio": RULE_RATIO, "classes": sorted(BULKY)},
           "primary": primary, "grid": grid, "pairs": rows,
           "gate_stopped_now": {"positives": [r["id"] for r in rows if r["gate_stopped"] and r["kind"] == "cleaned"],
                                "negatives": [r["id"] for r in rows if r["gate_stopped"] and r["kind"] != "cleaned"]},
           "stress": [{"id": sid, "a": str(local(b)), "b": str(local(a)),
                       "bulky_a": round(bulky_area(det(b), RULE_T), 4),
                       "bulky_b": round(bulky_area(det(a), RULE_T), 4)} for sid, b, a in stress]}
    (OUT / "part_b.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(primary, ensure_ascii=False, indent=1))
    for g in grid:
        print(f"t {g['t']:.2f} plocha {g['area']:.3f}: zachránené {g['rescued']} | prepustené podvrhy "
              f"{g['negatives_admitted_past_gate_and_cleaned']} | pravidlo na negatívoch {len(g['negatives_rule_fires'])} "
              f"| záťaž {len(g['stress_fires'])}/{g['stress_n']}")
    for r in rows:
        if r["gate_stopped"]:
            print(f"  {r['id']:<18} {r['kind']:<14} pred {r['bulky_before']:.4f} po {r['bulky_after']:.4f} "
                  f"{r['top_bulky_before']} -> {r.get('verdict_bypass', '-')}")
    viz_b(args, pop, local)


def viz_b(args, pop, local):
    """Pred | po s objemnými maskami (skóre >= RULE_T) pre dvojice zastavené bránou."""
    from launcher.hybrid_fusion import fuse
    vdir = OUT / "viz"
    vdir.mkdir(parents=True, exist_ok=True)
    for r in pop:
        if not fuse(r["signals"]).no_evidence:
            continue
        tiles = []
        for k in ("before", "after"):
            p = local(r[k])
            d = load_cache(args.cache, p)
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            m = union_mask(d, RULE_T, False, labels=BULKY)
            ov = img.copy()
            ov[m] = (0, 0, 230)
            img = cv2.addWeighted(img, 0.55, ov, 0.45, 0)
            for b in d["boxes"]:
                if b["label"] in BULKY and b["score"] >= RULE_T:
                    x0, y0, x1, y1 = map(int, b["box"])
                    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 120, 0), 2)
                    cv2.putText(img, f"{b['label']} {b['score']:.2f}", (x0, max(15, y0 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            s = 700 / img.shape[0]
            tiles.append(cv2.resize(img, (int(img.shape[1] * s), 700)))
        cv2.imwrite(str(vdir / f"B_{r['id'].replace('#', '_')}.jpg"), np.hstack(tiles),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


# --- PART C --------------------------------------------------------------------------
def unlabeled_sources() -> list[tuple[str, Path]]:
    """(meno scény, cesta) neanotovaných snímok podľa prereg; bez duplikátov (md5)."""
    import re
    img = re.compile(r"\.(jpe?g|png)$", re.I)
    out = []
    for n in range(53, 67):  # koreňové scény bez masky (discover_pairs ich preskakuje)
        d = DATASET / str(n)
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and img.search(p.name) and p.stem.lower().startswith("before"):
                out.append((f"ds{n}_{p.stem.replace(' ', '')}", p))
    bonus = DATASET / "bonus"
    for p in sorted(bonus.rglob("*")):
        if p.is_file() and img.search(p.name):
            if p.parent != bonus and not p.stem.lower().startswith("before"):
                continue  # z podpriečinkov len „pred“
            stem = (p.parent.name + "_" if p.parent != bonus else "") + p.stem
            out.append(("bonus_" + re.sub(r"[^A-Za-z0-9]+", "", stem)[:24], p))
    tests = DATASET / "!tests"
    for p in sorted(tests.rglob("*")):
        rel = p.relative_to(tests).parts
        if not p.is_file() or not img.search(p.name) or "Random photos" in rel or "upscaled" in rel:
            continue
        if not p.stem.lower().startswith("before"):
            continue
        tag = "_".join(re.sub(r"[^A-Za-z0-9]+", "", x) for x in rel[:-1])
        out.append((f"tests_{tag}", p))
    seen, uniq = set(), []
    for name, p in out:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append((name, p))
    return uniq


def verdict_fold_assignment(local) -> dict:
    """md5 snímky -> foldy verdiktovej CV (P28), v ktorých sa hodnotí jej dvojica.

    Rovnaké pravidlo ako jobs/p28_verdict_cv_p16.sh: skupina = číslo scény pre
    !masks_for_training/Dataset, inak „rodič/priečinok“; scéna z folds.json má svoj fold,
    ostatné md5(skupina) % 5. Pseudo-snímka sa z tréningu foldu K vyradí, ak niektorá jej
    dvojica (ako pred aj po) patrí foldu K — inak by model foldu hodnotil dvojicu, ktorú videl.
    """
    import re
    folds = json.loads((_PROJEKT / "results" / "cv" / "folds.json").read_text(encoding="utf-8"))["folds"]
    fold_of = {g: f["fold"] for f in folds for g in f["groups"]}
    out = defaultdict(set)
    for rec in json.loads(SIGNALS.read_text(encoding="utf-8")):
        parts = rec["before"].replace("\\", "/").split("/")
        parent, folder = parts[-3], parts[-2]
        m = re.match(r"^(\d+)", folder)
        g = m.group(1) if parent in ("!masks_for_training", "Dataset") and m else f"{parent}/{folder}"
        k = fold_of.get(g, int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % len(folds))
        for key in ("before", "after"):
            p = local(rec[key])
            if p.exists():
                out[hashlib.md5(p.read_bytes()).hexdigest()].add(k)
    return out


def compare_cv(args):
    """IoU po scénach: p16 + pseudo (P40b) proti tým istým foldom bez pseudo (P27 -> scene_cv_p16.json)."""
    new = json.loads(args.new.read_text(encoding="utf-8"))["per_pair"]
    base = json.loads(args.base.read_text(encoding="utf-8"))["per_pair"]
    common = sorted(set(new) & set(base))
    d = [new[k][0] - base[k][0] for k in common]
    try:
        from scipy.stats import wilcoxon
        wp = float(wilcoxon(d).pvalue)
    except Exception:
        wp = None
    res = {"n": len(common), "p40_pseudo": round(statistics.mean(new[k][0] for k in common), 4),
           "p27_cv_baseline": round(statistics.mean(base[k][0] for k in common), 4),
           "mean_diff": round(statistics.mean(d), 4), "better": sum(x > 0 for x in d),
           "worse": sum(x < 0 for x in d), "wilcoxon_p": wp}
    (OUT / "p40b_vs_p27_iou.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


def part_c(args):
    import build_custom_yolo_dataset as bcd
    local = resolve
    a = json.loads((OUT / "part_a.json").read_text(encoding="utf-8"))
    best = a["best_setting"]
    t, big = float(best[1:5]), best.endswith("big50")
    srcs = unlabeled_sources()
    pop = population()
    pop_md5 = {hashlib.md5(local(r[k]).read_bytes()).hexdigest() for r in pop for k in ("before", "after")}
    fold_of_md5 = verdict_fold_assignment(local)
    print(f"PART C: najlepšie nastavenie {best}, neanotovaných snímok {len(srcs)}")
    run_detection([p for _, p in srcs], args.cache, "C")

    src_root = args.pseudo_src
    if src_root.exists():
        shutil.rmtree(src_root)
    rows = []
    for name, p in srcs:
        det = load_cache(args.cache, p)
        mask = union_mask(det, t, big)
        in_pop = hashlib.md5(p.read_bytes()).hexdigest() in pop_md5
        # predpona pseudo_pop__ = snímka je aj v populácii verdiktu (podľa nej sa dá v jobe vyradiť)
        folder = src_root / (("pseudo_pop__" if in_pop else "pseudo__") + name)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, folder / ("before" + p.suffix.lower()))
        cv2.imwrite(str(folder / "mask.png"), mask.astype(np.uint8) * 255)
        kept = [b for b in det["boxes"] if b["score"] >= t and not (big and b["frac"] > BIG_BOX_FRAC)]
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        rows.append({"name": folder.name, "source": str(p.relative_to(DATASET)), "size": det["size"],
                     "in_verdict_population": in_pop,
                     "verdict_cv_folds": sorted(fold_of_md5.get(md5, set())), "boxes": len(kept),
                     "labels": dict(Counter(b["label"] for b in kept)),
                     "mask_frac": round(float(mask.mean()), 4)})
        print(f"  {folder.name:<40} {det['size']} boxov {len(kept):>3} maska {mask.mean():.3f}"
              + ("  [v populácii]" if in_pop else ""))
    out_root = args.pseudo_tiles
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    # všetko do train: validácia zostáva len na našich ručných značkách
    bcd.build_tiled_dataset(src_root=src_root, out_root=out_root, train_ratio=1.0, val_ratio=0.0,
                            min_area=50, tile_size=TILE, tile_overlap=TILE_OVERLAP, empty_ratio=0.15,
                            after_negatives=0, pad_tiles=True, jpeg_quality=95, dry_run=False,
                            exclude_dirs=set())
    bcd.write_data_yaml(out_root)
    imgs = sorted((out_root / "images" / "train").glob("*.jpg"))
    labs = [out_root / "labels" / "train" / (p.stem + ".txt") for p in imgs]
    nonempty = sum(1 for f in labs if f.exists() and f.read_text(encoding="utf-8").strip())
    res = {"best_setting": best, "sources": rows, "n_sources": len(rows),
           "n_in_verdict_population": sum(r["in_verdict_population"] for r in rows),
           "tiles_train": len(imgs), "tiles_with_labels": nonempty,
           "tiles_pop": sum(p.name.startswith("pseudo_pop__") for p in imgs),
           "pseudo_src": str(src_root), "pseudo_tiles": str(out_root)}
    (OUT / "part_c.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # pre p40b: ktoré pseudo-snímky treba vo folde K vyradiť (ich dvojica verdiktu patrí foldu K v P28)
    lines = [f"{r['name']}\t{','.join(map(str, r['verdict_cv_folds'])) or '-'}" for r in rows]
    (out_root / "verdict_folds.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    contact_sheet(rows, src_root)
    print({k: v for k, v in res.items() if k != "sources"})


def contact_sheet(rows, src_root: Path):
    """Náhľad pseudo-masiek pre vizuálnu kontrolu (červená = pseudo-maska)."""
    cells = []
    for r in rows:
        d = src_root / r["name"]
        img = cv2.imread(str(next(d.glob("before.*"))), cv2.IMREAD_COLOR)
        m = cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        ov = img.copy()
        ov[m] = (0, 0, 230)
        img = cv2.addWeighted(img, 0.55, ov, 0.45, 0)
        s = 300 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        cell = np.full((320, 300, 3), 255, np.uint8)
        cell[20:20 + img.shape[0], :img.shape[1]] = img
        cv2.putText(cell, r["name"][:38], (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cells.append(cell)
    cols = 6
    while len(cells) % cols:
        cells.append(np.full((320, 300, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    (OUT / "viz").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "viz" / "C_pseudo_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    global OUT, DATASET, SIGNALS, STRESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["part_a", "part_b", "part_c", "compare_cv"])
    ap.add_argument("--out", type=Path, default=OUT, help="priečinok výsledkov (JSON, viz)")
    ap.add_argument("--pairs-root", type=Path, default=None,
                    help="koreň anotovaných párov (predvolene ako discover_pairs: Dataset/!masks_for_training)")
    ap.add_argument("--dataset", type=Path, default=DATASET, help="koreň Dataset/ (zdroje PART C, mapovanie ciest)")
    ap.add_argument("--signals", type=Path, default=SIGNALS)
    ap.add_argument("--stress", type=Path, default=STRESS)
    ap.add_argument("--cached-only", action="store_true", help="PART A len zo snímok v cache (čiastočný beh)")
    ap.add_argument("--new", type=Path, help="compare_cv: scene_cv JSON behu P40b")
    ap.add_argument("--base", type=Path, default=_PROJEKT / "results" / "cv" / "scene_cv_p16.json",
                    help="compare_cv: základ = krížová validácia p16 (P27, IoU 0.611)")
    ap.add_argument("--cache", type=Path, default=OUT / "cache",
                    help="cache detekcií (boxy + masky), dá sa zmazať a pregenerovať")
    ap.add_argument("--pseudo-src", type=Path, default=_PROJEKT / "datasets" / "custom" / "pseudo_src")
    ap.add_argument("--pseudo-tiles", type=Path, default=_PROJEKT / "datasets" / "custom" / "pseudo_tiles_yolo")
    args = ap.parse_args()
    OUT, DATASET, SIGNALS, STRESS = args.out, args.dataset, args.signals, args.stress
    OUT.mkdir(parents=True, exist_ok=True)
    {"part_a": part_a, "part_b": part_b, "part_c": part_c, "compare_cv": compare_cv}[args.part](args)


if __name__ == "__main__":
    main()
