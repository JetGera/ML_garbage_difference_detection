"""Experiment: súčasné detektory úprav na generatívnych „po“ (15.11.2026).

Otázka: zachytí niektorý verejný detektor šesť fotografií „po“, v ktorých generatívny
model vymazal odpad (populácia „generated“ v results/forensics/pairs.json), bez toho,
aby označil poctivé upratovania? TruFor (results/forensics/trufor.json) zachytil 1 zo 6,
AUC 0,36. Literatúra (INP-X, DailyBench 2026) hovorí, že pri odstránení objektu sú
detektory blízko náhody — tu sa to overuje na vlastných dátach.

Detektory (kód v ../third_party, spúšťa sa cez vlastné obaly v tools/edit_detectors/):

  B-Free          (grip-unina, CVPR 2025) — celoobrazová detekcia syntetického obsahu,
                  ViT DINOv2-reg4, logit > 0 = syntetické. Licencia GRIP-UNINA: iba
                  nekomerčné a informačné účely, citovať autorov.
  DiffusionPrint  (mever-team, CVPRW 2026) — TruFor s odtlačkom DiffusionPrint namiesto
                  noiseprint++, natrénovaný na inpaintingu TGIF (SD2/SDXL/Flux); dáva
                  skóre detekcie aj mapu lokalizácie. Váhy CC-BY-4.0.
  TruFor          — prevzaté čísla z klastra (bez nového behu).

Populácie (cesty z klastra sa mapujú ako local() v tools/eval_removed_matching.py):
generované „po“ (6), poctivé „po“ (64), syntetické podvrhy paintover / still_garbage /
partial (results/eval_hybrid/fakes_current), ostatné „po“ a všetky „pred“ ako ďalšie
skutočné fotky na falošný poplach.

Pracovný bod: prah, pri ktorom zostane aspoň 95 % poctivých „po“ pod prahom (≤ 3 zo 64).
Robustnosť: generované aj poctivé „po“ sa prekódujú do JPEG q75, zmenšia/zväčšia na
dlhšiu stranu 1600 px a oboje; meria sa AUC aj zachytenie pri pôvodnom prahu.

Lokalizácia: mapa DiffusionPrint (a TruFor) proti maske odpadu z „pred“
(Dataset/!masks_for_training/<scéna>/mask*.png, scény 1, 3, 17; generované „po“ sú
zarovnané s „pred“) a proti mape rozdielu |pred − po| pre všetkých šesť.

    python tools/exp_edit_detectors.py run        # obaly na GPU (fp16, batch 1)
    python tools/exp_edit_detectors.py analyze    # tabuľky + summary.json
    python tools/exp_edit_detectors.py exif       # EXIF štatistika pre úlohu 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

_PROJEKT = Path(__file__).resolve().parents[1]
DATASET = _PROJEKT.parent / "Dataset"
FAKES = _PROJEKT / "results" / "eval_hybrid" / "fakes_current"
PAIRS = _PROJEKT / "results" / "forensics" / "pairs.json"
TRUFOR = _PROJEKT / "results" / "forensics" / "trufor.json"
TRUFOR_MAPS = _PROJEKT / "results" / "forensics" / "trufor.maps.npz"
OUT = _PROJEKT / "results" / "exp_edit_detectors"
WRAPPERS = Path(__file__).resolve().parent / "edit_detectors"
PY = sys.executable

VARIANTS = ("orig", "jpeg75", "resize1600", "resize1600_jpeg75")
ROBUST_GROUPS = ("generated", "honest")
MAIN_GROUPS = ("generated", "honest", "synthetic_paintover", "synthetic_still_garbage",
               "synthetic_partial", "before")


def local(path: str) -> Path:
    """Cesta z klastra → lokálna (rovnako ako tools/eval_removed_matching.py)."""
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    return FAKES / Path(path).name


def group_of(pair: dict) -> str:
    if pair["population"] == "generated":
        return "generated"
    if pair["population"] == "identical":
        return "identical"
    if pair["kind"] == "cleaned":
        return "honest"
    if "/eval_hybrid/fakes/" in pair["after"]:
        return f"synthetic_{pair['kind']}"
    return f"real_negative_{pair['kind']}"


def build_items(pairs: List[dict]) -> Dict[str, dict]:
    """Jedinečné obrázky: lokálna cesta → skupina, id dvojíc, cesta na klastri."""
    items: Dict[str, dict] = {}
    for p in pairs:
        for role in ("after", "before"):
            lp = str(local(p[role]))
            grp = group_of(p) if role == "after" else "before"
            rec = items.setdefault(lp, {"group": grp, "role": role, "ids": [],
                                        "cluster_path": p[role]})
            rec["ids"].append(p["id"])
            if role == "after" and rec["role"] == "before":
                # „po“ jednej dvojice je zároveň „pred“ inej — prednosť má „po“
                rec.update(group=grp, role="after")
    return items


# ---------------------------------------------------------------- varianty (robustnosť)

def make_variant(src: str, variant: str, workdir: Path) -> str:
    if variant == "orig":
        return src
    dst = workdir / variant / (hashlib.md5(src.encode()).hexdigest()[:10] + "_" + Path(src).stem
                                + (".jpg" if variant.endswith("jpeg75") else ".png"))
    if dst.exists():
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    if variant.startswith("resize1600"):
        s = 1600 / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    if variant.endswith("jpeg75"):
        img.save(dst, quality=75)
    else:
        img.save(dst)
    return str(dst)


def key(variant: str, path: str) -> str:
    return f"{variant}|{path}"


def cmd_run(args) -> None:
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    items = build_items(pairs)
    missing = [p for p in items if not Path(p).exists()]
    if missing:
        print(f"chýba {len(missing)} súborov, napr. {missing[:3]}")
    workdir = Path(args.workdir) if args.workdir else Path(tempfile.gettempdir()) / "exp_edit_detectors_variants"
    jobs = []
    for path, rec in sorted(items.items()):
        if path in missing:
            continue
        for v in VARIANTS:
            if v != "orig" and rec["group"] not in ROBUST_GROUPS:
                continue
            jobs.append({"key": key(v, path), "path": make_variant(path, v, workdir),
                         "group": rec["group"], "variant": v})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    jobs_path = workdir / "jobs.json"
    jobs_path.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    print(f"{len(items)} obrázkov, {len(jobs)} úloh (varianty v {workdir})")
    # -I: kód tretej strany nevidí aktuálny priečinok ani PYTHONPATH
    if "bfree" in args.detectors:
        subprocess.run([PY, "-I", str(WRAPPERS / "bfree_wrapper.py"), "--jobs", str(jobs_path),
                        "--out", str(OUT / "bfree.json"), "--fp16"], check=True)
    if "dprint" in args.detectors:
        subprocess.run([PY, "-I", str(WRAPPERS / "diffusionprint_wrapper.py"), "--jobs", str(jobs_path),
                        "--out", str(OUT / "diffusionprint.json"),
                        "--maps", str(OUT / "diffusionprint_maps.npz"), "--fp16"], check=True)


# ---------------------------------------------------------------- metriky

def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(skóre pozitívu > skóre negatívu), zhoda = ½."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auc_ci(pos: Sequence[float], neg: Sequence[float], n_boot: int = 2000, seed: int = 0):
    """95 % bootstrap interval (prevzorkovanie pozitív aj negatív zvlášť)."""
    rng = random.Random(seed)
    vals = sorted(auc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg])
                  for _ in range(n_boot))
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def threshold_keep95(honest: Sequence[float]) -> float:
    """Najnižší prah, nad ktorým je najviac 5 % poctivých (skóre > prah = poplach)."""
    s = sorted(honest, reverse=True)
    k = int(math.floor(0.05 * len(s)))  # povolený počet poctivých nad prahom
    return s[k]


def ext(path: str) -> str:
    suf = Path(path).suffix.lower()
    return "jpg" if suf in (".jpg", ".jpeg") else suf.lstrip(".")


def read_mask(scene_dir: Path) -> Optional[np.ndarray]:
    for cand in sorted(scene_dir.glob("*")):
        if cand.name.lower().startswith("mask") and cand.suffix.lower() == ".png":
            m = np.array(Image.open(cand))
            m = m[..., :3].max(-1) if m.ndim == 3 else m
            return m > 0
    return None


def lab(path: str) -> np.ndarray:
    return cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)


def diff_map(before: str, after: str) -> Optional[np.ndarray]:
    """|pred − po| v Lab po rozmazaní σ=3; generované „po“ sú zarovnané s „pred“."""
    b, a = lab(before), lab(after)
    if b.shape != a.shape:
        return None
    return np.linalg.norm(cv2.GaussianBlur(b, (0, 0), 3) - cv2.GaussianBlur(a, (0, 0), 3), axis=2)


def spearman(x: np.ndarray, y: np.ndarray, max_n: int = 200_000, seed: int = 0) -> float:
    from scipy.stats import spearmanr
    x, y = x.ravel(), y.ravel()
    if x.size > max_n:
        idx = np.random.default_rng(seed).choice(x.size, max_n, replace=False)
        x, y = x[idx], y[idx]
    return float(spearmanr(x, y).statistic)


def loc_metrics(pmap: np.ndarray, mask: Optional[np.ndarray], diff: Optional[np.ndarray]) -> dict:
    """Zasiahne mapa oblasť bývalého odpadu? pmap v [0,1] v rozlíšení siete."""
    h, w = pmap.shape
    out: dict = {}
    if diff is not None:
        out["spearman_diff"] = spearman(pmap, cv2.resize(diff, (w, h), interpolation=cv2.INTER_AREA))
    if mask is None:
        return out
    m = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.25
    if m.sum() == 0 or m.all():
        return out
    from scipy.stats import rankdata
    r = rankdata(pmap.ravel())
    n1, n0 = int(m.sum()), int((~m).sum())
    out["pixel_auc"] = float((r[m.ravel()].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    out["mean_in"], out["mean_out"] = float(pmap[m].mean()), float(pmap[~m].mean())
    b = pmap > 0.5
    out["iou05"] = float((b & m).sum() / max((b | m).sum(), 1))
    # top 1 % pixelov mapy: aký podiel leží v (mierne rozšírenej) maske
    rad = max(1, int(0.01 * math.hypot(h, w)))
    md = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)) > 0
    top = pmap >= np.quantile(pmap, 0.99)
    out["mask_frac"] = float(md.mean())
    out["top1_in_mask"] = float((top & md).sum() / max(top.sum(), 1))
    out["lift_top1"] = out["top1_in_mask"] / max(out["mask_frac"], 1e-9)
    # zásah: väčšina najsilnejších pixelov v maske A mapa celkovo radí masku vyššie
    # (pixel-AUC ≥ 0,75) — samotné „top 1 % v maske“ by pri veľkej ploche (paintover 55 %) bolo lacné
    out["hit"] = bool(out["top1_in_mask"] > 0.5 and out["pixel_auc"] >= 0.75)
    return out


def synthetic_gt(group: str, after_path: str, scene: str) -> Optional[np.ndarray]:
    """Oblasť úpravy syntetického podvrhu, presne podľa tools/eval_hybrid.py.

    paintover: spodných 55 % záberu jednou farbou; still_garbage: maska odpadu scény
    zmenšená na „po“ (INTER_NEAREST), vložené pixely z „pred“; partial: väčšia polovica
    komponentov tej masky.
    """
    h, w = cv2.imread(after_path, cv2.IMREAD_GRAYSCALE).shape[:2]
    if group == "synthetic_paintover":
        m = np.zeros((h, w), bool)
        m[int(h * 0.45):, :] = True
        return m
    scene_dir = DATASET / "!masks_for_training" / scene
    cand = [c for c in sorted(scene_dir.glob("*")) if c.name.lower().startswith("mask") and c.suffix.lower() == ".png"]
    if not cand:
        return None
    raw = cv2.imdecode(np.fromfile(str(cand[0]), np.uint8), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize((raw > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if group == "synthetic_partial":
        n, labels = cv2.connectedComponents(m.astype(np.uint8))
        areas = sorted(((i, int((labels == i).sum())) for i in range(1, n)), key=lambda x: -x[1])
        keep = {i for i, _ in areas[: max(1, int(round(len(areas) * 0.5)))]}
        m = np.isin(labels, list(keep)) if keep else m
    return m


# ---------------------------------------------------------------- analýza

def detector_scores(items: Dict[str, dict]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """detektor → variant → lokálna cesta → skóre (vyššie = podozrivejšie)."""
    scores: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    bf = json.loads((OUT / "bfree.json").read_text(encoding="utf-8"))
    dp = json.loads((OUT / "diffusionprint.json").read_text(encoding="utf-8"))
    for k, rec in bf.items():
        if "logit" in rec:
            v, p = k.split("|", 1)
            scores["B-Free (logit)"][v][p] = rec["logit"]
    for k, rec in dp.items():
        if "det" in rec:
            v, p = k.split("|", 1)
            scores["DiffusionPrint (det)"][v][p] = rec["det"]
            scores["DiffusionPrint (map p99)"][v][p] = rec["map_p99"]
    tf = json.loads(TRUFOR.read_text(encoding="utf-8"))
    by_cluster = {rec["cluster_path"]: p for p, rec in items.items()}
    for cp, rec in tf.items():
        if rec.get("score") is not None and cp in by_cluster:
            scores["TruFor (cluster)"]["orig"][by_cluster[cp]] = rec["score"]
            scores["TruFor map p99 (cluster)"]["orig"][by_cluster[cp]] = rec["map_p99"]
    return scores


def fmt_q(vals: Sequence[float]) -> str:
    if not vals:
        return "—"
    v = sorted(vals)
    q = lambda f: v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]  # noqa: E731
    return f"{statistics.median(v):.3f} [{q(.25):.3f}; {q(.75):.3f}]"


def cmd_analyze(args) -> None:
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    scores = detector_scores(items)
    by_group: Dict[str, List[str]] = defaultdict(list)
    for p, rec in items.items():
        by_group[rec["group"]].append(p)
    gen_paths = sorted(by_group["generated"])
    summary: dict = {"groups_n": {g: len(v) for g, v in by_group.items()}, "detectors": {}}

    print("=== Skupiny ===")
    for g, v in sorted(by_group.items()):
        print(f"  {g:<34} {len(v):>3}  formáty {dict(Counter(ext(x) for x in v))}")

    for det, per_var in scores.items():
        orig = per_var["orig"]
        g = lambda grp, sc=orig: [sc[p] for p in by_group[grp] if p in sc]  # noqa: E731
        gen, hon = g("generated"), g("honest")
        hon_png = [orig[p] for p in by_group["honest"] if p in orig and ext(p) == "png"]
        thr = threshold_keep95(hon)
        d = {"threshold_keep95": thr,
             "auc_gen_vs_honest": auc(gen, hon), "auc_ci95": auc_ci(gen, hon),
             "auc_gen_vs_honest_png": auc(gen, hon_png), "n_honest_png": len(hon_png),
             "auc_gen_vs_before": auc(gen, g("before")),
             "groups": {}, "robustness": {}}
        print(f"\n=== {det} ===  prah (≥95 % poctivých pod ním) = {thr:.4f}")
        print(f"  AUC generované vs poctivé „po“: {d['auc_gen_vs_honest']:.3f} "
              f"[{d['auc_ci95'][0]:.2f}; {d['auc_ci95'][1]:.2f}];  len PNG poctivé "
              f"(n={len(hon_png)}): {d['auc_gen_vs_honest_png']:.3f};  vs „pred“: {d['auc_gen_vs_before']:.3f}")
        for grp in list(MAIN_GROUPS) + sorted(k for k in by_group if k not in MAIN_GROUPS):
            vals = g(grp)
            if not vals:
                continue
            above = sum(v > thr for v in vals)
            d["groups"][grp] = {"n": len(vals), "median": statistics.median(vals),
                                "above_thr": above, "rate": above / len(vals)}
            print(f"  {grp:<34} n={len(vals):>3}  {fmt_q(vals):>28}  nad prahom {above}/{len(vals)}")
        for fmt_ in ("png", "jpg"):
            vals = [orig[p] for p in by_group["honest"] + by_group["before"] if p in orig and ext(p) == fmt_]
            d[f"real_photos_{fmt_}_median"] = statistics.median(vals) if vals else None
        d["per_generated"] = {items[p]["ids"][0]: orig.get(p) for p in gen_paths}
        for v in VARIANTS[1:]:
            sc = per_var.get(v, {})
            gv = [sc[p] for p in by_group["generated"] if p in sc]
            hv = [sc[p] for p in by_group["honest"] if p in sc]
            if not gv or not hv:
                continue
            thr_v = threshold_keep95(hv)
            r = {"auc": auc(gv, hv), "gen_above_orig_thr": sum(x > thr for x in gv),
                 "honest_above_orig_thr": sum(x > thr for x in hv), "n_honest": len(hv),
                 "gen_above_recal_thr": sum(x > thr_v for x in gv),
                 "per_generated": {items[p]["ids"][0]: sc.get(p) for p in gen_paths}}
            d["robustness"][v] = r
            print(f"  [{v}] AUC {r['auc']:.3f}; pri pôvodnom prahu: generované {r['gen_above_orig_thr']}/6, "
                  f"poctivé {r['honest_above_orig_thr']}/{len(hv)}; pri novom prahu generované "
                  f"{r['gen_above_recal_thr']}/6")
        summary["detectors"][det] = d

    # ---------------- lokalizácia
    print("\n=== Lokalizácia (generované „po“, syntetické podvrhy) ===")
    dp = json.loads((OUT / "diffusionprint.json").read_text(encoding="utf-8"))
    dpm = np.load(OUT / "diffusionprint_maps.npz")
    tf = json.loads(TRUFOR.read_text(encoding="utf-8"))
    tfm = np.load(TRUFOR_MAPS)
    pair_by_after = {str(local(p["after"])): p for p in pairs}
    loc: Dict[str, dict] = {}
    targets = gen_paths + sorted(by_group.get("synthetic_paintover", [])) \
        + sorted(by_group.get("synthetic_still_garbage", [])) + sorted(by_group.get("synthetic_partial", []))
    for path in targets:
        p = pair_by_after[path]
        before = str(local(p["before"]))
        grp = items[path]["group"]
        diff = None
        if grp == "generated":
            # generované „po“ je zarovnané s „pred“ → maska odpadu z „pred“ platí priamo
            mask = read_mask(Path(before).parent)
            diff = diff_map(before, path)
        else:
            mask = synthetic_gt(grp, path, p["id"].split("_", 1)[1])
        rec = {"id": p["id"], "group": items[path]["group"],
               "gt": "mask" if mask is not None else ("diff_only" if diff is not None else "none")}
        if mask is not None:
            rec["gt_mask_frac"] = float(mask.mean())
        for v in VARIANTS:
            r = dp.get(key(v, path))
            if r and "map_key" in r:
                rec[f"DiffusionPrint/{v}"] = loc_metrics(dpm[r["map_key"]].astype(np.float32) / 255, mask, diff)
        t = tf.get(items[path]["cluster_path"])
        if t and t.get("map_key") in tfm:
            rec["TruFor/orig"] = loc_metrics(tfm[t["map_key"]].astype(np.float32) / 255, mask, diff)
        loc[p["id"]] = rec
        show = lambda m: (f"AUC={m.get('pixel_auc', float('nan')):.2f} top1%∈maska={m.get('top1_in_mask', float('nan')):.2f} "  # noqa: E731
                          f"(plocha {m.get('mask_frac', float('nan')):.2f}) ρ(diff)={m.get('spearman_diff', float('nan')):+.2f}")
        print(f"  {p['id']:<20} gt={rec['gt']:<9} DP: {show(rec.get('DiffusionPrint/orig', {}))}")
        if "TruFor/orig" in rec:
            print(f"  {'':<20} {'':<12} TF: {show(rec['TruFor/orig'])}")
    summary["localization"] = loc

    # sumár lokalizácie
    agg = {}
    for det_v in ["DiffusionPrint/orig", "TruFor/orig"] + [f"DiffusionPrint/{v}" for v in VARIANTS[1:]]:
        for grp in ("generated", "synthetic_paintover", "synthetic_still_garbage", "synthetic_partial"):
            rows = [r[det_v] for r in loc.values() if r["group"] == grp and det_v in r]
            with_mask = [m for m in rows if "pixel_auc" in m]
            agg[f"{det_v}|{grp}"] = {
                "n_mask": len(with_mask),
                "hits": sum(m["hit"] for m in with_mask),
                "median_pixel_auc": statistics.median([m["pixel_auc"] for m in with_mask]) if with_mask else None,
                "median_spearman_diff": statistics.median([m["spearman_diff"] for m in rows if "spearman_diff" in m])
                if any("spearman_diff" in m for m in rows) else None,
            }
    summary["localization_summary"] = agg
    for k, v in agg.items():
        if v["n_mask"] or v["median_spearman_diff"] is not None:
            print(f"  {k:<44} zásahy {v['hits']}/{v['n_mask']}  medián pixel-AUC {v['median_pixel_auc']}  "
                  f"medián ρ(diff) {v['median_spearman_diff']}")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nzapísané: {OUT / 'summary.json'}")


# ---------------------------------------------------------------- úloha 2: EXIF

EXIF_IFD, GPS_IFD = 0x8769, 0x8825


def _gps_deg(vals, ref) -> Optional[float]:
    try:
        d, m, sec = (float(x) for x in vals)
    except Exception:  # noqa: BLE001
        return None
    v = d + m / 60 + sec / 3600
    return -v if str(ref).upper().startswith(("S", "W")) else v


def exif_raw(path: Path) -> dict:
    """EXIF jedného súboru. Súradnice a čas (kľúče s „_“) zostanú len v pamäti, do JSON nejdú."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(EXIF_IFD) if ex else {}
            gps = ex.get_ifd(GPS_IFD) if ex else {}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    dto = sub.get(36867)  # DateTimeOriginal
    off = sub.get(36881) or sub.get(36880)  # OffsetTimeOriginal / OffsetTime
    utc = None
    if dto and off:
        from datetime import datetime, timezone
        try:
            utc = datetime.strptime(f"{dto.strip()} {off.strip()}",
                                    "%Y:%m:%d %H:%M:%S %z").astimezone(timezone.utc)
        except ValueError:
            utc = None
    lat = _gps_deg(gps.get(2), gps.get(1)) if gps.get(2) else None
    lon = _gps_deg(gps.get(4), gps.get(3)) if gps.get(4) else None
    return {
        "has_exif": bool(ex) and len(ex) > 0,
        "datetime_original": bool(dto),
        "datetime_any": bool(dto or sub.get(36868) or ex.get(306)),
        "offset_time": bool(off),
        "gps_latlon": lat is not None and lon is not None,
        "make_model": bool(ex.get(271) or ex.get(272)),
        "model": str(ex.get(272) or "").strip("\x00 ") or None,
        "software": str(ex.get(305) or "").strip("\x00 ") or None,
        "_utc": utc, "_lat": lat, "_lon": lon,
    }


def sun_elevation(lat: float, lon: float, utc) -> float:
    """Výška Slnka nad obzorom v stupňoch (zjednodušené vzorce NOAA, presnosť ~0,5°)."""
    doy = utc.timetuple().tm_yday
    hour = utc.hour + utc.minute / 60 + utc.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    ha = math.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def mean_luma(path: Path) -> float:
    return float(np.asarray(Image.open(path).convert("L"), dtype=np.float32).mean())


def cmd_exif(args) -> None:
    files = sorted(p for p in DATASET.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp"))
    raw = {str(p.relative_to(DATASET)): exif_raw(p) for p in files}
    info = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in raw.items()}
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    eval_paths = {str(local(p[r]).relative_to(DATASET)) for p in pairs for r in ("before", "after")
                  if "/dp/Dataset/" in p[r]}

    # lacná náhrada kontroly čas ↔ obsah: poradie a odstup časov, vzdialenosť GPS,
    # výška Slnka v čase záberu proti jasu fotky (noc so svetlou fotkou = podozrivé)
    pair_rows = []
    for p in pairs:
        if "/dp/Dataset/" not in p["before"] or "/dp/Dataset/" not in p["after"]:
            continue
        kb, ka = (str(local(p[r]).relative_to(DATASET)) for r in ("before", "after"))
        b, a = raw.get(kb, {}), raw.get(ka, {})
        row = {"id": p["id"], "kind": p["kind"], "population": p["population"],
               "before_dto": b.get("datetime_original", False), "after_dto": a.get("datetime_original", False),
               "before_gps": b.get("gps_latlon", False), "after_gps": a.get("gps_latlon", False)}
        if b.get("_utc") and a.get("_utc"):
            row["dt_minutes"] = round((a["_utc"] - b["_utc"]).total_seconds() / 60, 1)
        if b.get("gps_latlon") and a.get("gps_latlon"):
            row["gps_dist_m"] = round(haversine_m(b["_lat"], b["_lon"], a["_lat"], a["_lon"]), 1)
        for tag, r, k in (("before", b, kb), ("after", a, ka)):
            if r.get("_utc") and r.get("gps_latlon"):
                row[f"sun_elev_{tag}"] = round(sun_elevation(r["_lat"], r["_lon"], r["_utc"]), 1)
                row[f"luma_{tag}"] = round(mean_luma(DATASET / k), 1)
        pair_rows.append(row)
    with_dt = [r for r in pair_rows if "dt_minutes" in r]
    with_sun = [r for r in pair_rows if "sun_elev_after" in r]
    with_gps = [r for r in pair_rows if "gps_dist_m" in r]
    proxy = {
        "pairs_considered": len(pair_rows),
        "pairs_both_dto": sum(r["before_dto"] and r["after_dto"] for r in pair_rows),
        "pairs_both_dto_offset": len(with_dt),
        "pairs_with_dt_by_kind": dict(Counter(f"{r['population']}/{r['kind']}" for r in with_dt)),
        "generated_after_with_dto": [r["id"] for r in pair_rows if r["population"] == "generated" and r["after_dto"]],
        "dt_minutes_median": statistics.median([r["dt_minutes"] for r in with_dt]) if with_dt else None,
        "dt_minutes_range": [min(r["dt_minutes"] for r in with_dt), max(r["dt_minutes"] for r in with_dt)]
        if with_dt else None,
        "dt_negative": [r["id"] for r in with_dt if r["dt_minutes"] < 0],
        "dt_over_24h": [r["id"] for r in with_dt if abs(r["dt_minutes"]) > 24 * 60],
        "gps_dist_median_m": statistics.median([r["gps_dist_m"] for r in with_gps]) if with_gps else None,
        "gps_dist_max_m": max(r["gps_dist_m"] for r in with_gps) if with_gps else None,
        "gps_dist_over_100m": [r["id"] for r in with_gps if r["gps_dist_m"] > 100],
        "sun_below_horizon_after": [r["id"] for r in with_sun if r["sun_elev_after"] < 0],
        "sun_elev_after_range": [min(r["sun_elev_after"] for r in with_sun), max(r["sun_elev_after"] for r in with_sun)]
        if with_sun else None,
    }

    def stats(keys) -> dict:
        rows = [info[k] for k in keys if k in info and "error" not in info[k]]
        out = {"n": len(rows)}
        for f in ("has_exif", "datetime_original", "datetime_any", "offset_time", "gps_latlon", "make_model"):
            out[f] = sum(r[f] for r in rows)
        out["dto_and_gps"] = sum(r["datetime_original"] and r["gps_latlon"] for r in rows)
        out["models"] = dict(Counter(r["model"] for r in rows if r["model"]).most_common(10))
        out["software"] = dict(Counter(r["software"] for r in rows if r["software"]).most_common(10))
        out["by_ext"] = {e: sum(1 for k in keys if k in info and ext(k) == e) for e in ("jpg", "png")}
        out["dto_by_ext"] = {e: sum(1 for k in keys if k in info and ext(k) == e and info[k].get("datetime_original"))
                             for e in ("jpg", "png")}
        return out

    res = {"all_dataset": stats(list(info)), "eval_pairs_images": stats(sorted(eval_paths)),
           "pair_proxy": proxy, "pairs": pair_rows, "per_file": info}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exif.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k in ("all_dataset", "eval_pairs_images", "pair_proxy"):
        print(k, res[k])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--detectors", nargs="+", default=["bfree", "dprint"])
    r.add_argument("--workdir", default=None, help="kam uložiť JPEG/zmenšené varianty (predvolene TEMP)")
    sub.add_parser("analyze")
    sub.add_parser("exif")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze, "exif": cmd_exif}[args.cmd](args)


if __name__ == "__main__":
    main()
