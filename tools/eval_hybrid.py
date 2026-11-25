"""Hybrid-method evaluation harness (synthetic GT).

Two modes:
  extract  — build the labeled pair set (positives = cleaned dataset pairs;
             negatives = self-pairs, "still garbage" tests, synthetic paint-over
             fakes) and extract every hybrid signal once, caching to JSON.
             Signals: YOLO removal (count/area), ChangeFormer change_ratio,
             aligned-diff change + flat_fill (anti-tamper), EfficientNet
             dirty-delta, CLIP litter-delta, LoFTR overlap.
  search   — read the cache, grid-search fusion weights + rules via 5-fold CV,
             report ROC-AUC / accuracy separating cleaned vs not-cleaned, and
             compare ChangeFormer vs aligned-diff as the change signal.

Usage (from projekt/ in projekt-base):
  python tools/eval_hybrid.py extract [--limit N] [--fakes K]
  python tools/eval_hybrid.py search
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

from extract_method_metrics import DEFAULT_DATASET_ROOT, discover_pairs  # noqa: E402
from hybrid_population import NEG_KINDS, drop_mirrored_extras  # noqa: E402

OUT_DIR = _PROJEKT / "results" / "eval_hybrid"
# Cesta ku cache sa dá prebiť premennou. Dôvod je konkrétny: `jobs/hybrid_check.sh`
# tvrdil, že cache je „unikátna na tag", ale unikátnosť robil len presunom starého
# súboru na začiatku a kópiou na konci. Pri DVOCH súbežných úlohách (21.09. bežali
# 87240 a 87241 naraz na gpu01) obe písali do toho istého `signals.json`, navzájom si
# ho prepisovali a jedna druhej odniesla rozpracovaný súbor príkazom `mv`. Výsledok:
# kópia jednej úlohy mala 182 položiek namiesto 187 a čísla oboch behov boli zmiešané.
CACHE = Path(os.environ.get("HYBRID_SIGNALS_CACHE") or (OUT_DIR / "signals.json"))
FAKE_DIR = OUT_DIR / "fakes"
TESTS_ROOT = DEFAULT_DATASET_ROOT.parent / "!tests"

SIGNAL_KEYS = [
    "yolo_area_removal", "yolo_count_removal", "cf_change", "ad_change",
    "dirty_delta", "clip_litter_delta",
]

# Extra fields needed for the evidence gate / confidence weighting / signed
# deltas. Cache entries lacking these are re-extracted.
REQUIRED_EXTRA = [
    "before_conf", "before_inst", "before_area_ratio", "dirty_signed", "clip_signed",
    "fov_coverage",
]


# ----------------------------------------------------------------------
# Labeled set
# ----------------------------------------------------------------------

def _atomic_imwrite(out_path: Path, image) -> None:
    """Zapíše obrázok cez dočasný súbor a premenovanie.

    Podvrhy sa generujú znova na začiatku každej extrakcie (deterministicky, obsah je
    zakaždým rovnaký). Keď však beží viac úloh naraz, štart jednej prepisuje súbory,
    ktoré druhá práve číta — a rozpísaný PNG by sa načítal ako poškodený. `os.replace`
    je atomický, takže čitateľ vidí buď starý, alebo nový celý súbor.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(out_path.suffix or ".png", image)
    if not ok:
        raise OSError(f"cv2.imencode zlyhal: {out_path}")
    data = encoded.tobytes()
    # Nemenný obsah sa neprepisuje. Samotné premenovanie na NFS nestačí: čitateľ na inom
    # uzle, ktorý má starý súbor otvorený, ho po nahradení stratí (26.09.2026 tak padol
    # `19_framedout.png` s „libpng Read Error", keď súbežne štartoval iný `hybrid_check`).
    # Podvrhy sú deterministické, takže po prvom behu sa už nič nenahrádza.
    if out_path.exists() and out_path.stat().st_size == len(data) and out_path.read_bytes() == data:
        return
    tmp = out_path.with_name(f"{out_path.stem}.tmp{os.getpid()}{out_path.suffix}")
    tmp.write_bytes(data)
    os.replace(tmp, out_path)


def _make_paintover(before_path: Path, out_path: Path) -> Path:
    before = cv2.imread(str(before_path))
    fake = before.copy()
    h, w = fake.shape[:2]
    fake[int(h * 0.45):, :] = before[int(h * 0.9), int(w * 0.5)].tolist()
    _atomic_imwrite(out_path, fake)
    return out_path


def _make_still_garbage(before_path, after_path, mask_path, out_path: Path, fraction: float = 1.0) -> Path | None:
    """Composite the before-trash (from GT mask) back onto the after image.

    Produces a realistic "trash still present" negative: the after gets the
    original litter pasted at its (normalized) location. fraction<1 keeps only
    the largest components → a "partial cleanup" negative. Geometry is
    approximate (same-frame paste); the point is that the after now contains
    litter, so YOLO area-removal correctly drops toward 0.
    """
    before = cv2.imread(str(before_path))
    after = cv2.imread(str(after_path))
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if before is None or after is None or m is None:
        return None
    h, w = after.shape[:2]
    before_r = cv2.resize(before, (w, h))
    mask_r = cv2.resize((m > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if fraction < 1.0:
        n, labels = cv2.connectedComponents(mask_r.astype(np.uint8))
        areas = sorted(((i, int((labels == i).sum())) for i in range(1, n)), key=lambda x: -x[1])
        keep = {i for i, _ in areas[: max(1, int(round(len(areas) * fraction)))]}
        mask_r = np.isin(labels, list(keep)) if keep else mask_r
    if int(mask_r.sum()) < 50:
        return None
    comp = after.copy()
    comp[mask_r] = before_r[mask_r]
    _atomic_imwrite(out_path, comp)
    return out_path


IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _explicit_pair(folder: Path) -> tuple[Path, Path] | None:
    """Pick (before, after) from a pair folder.

    Handles the 'Already clean' folders where BOTH files are named "after N"
    (no cleanup happened, so the author had no 'before'): falls back to the two
    images in sorted order.
    """
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMG_SUFFIXES)
    if not files:
        return None
    before = next((f for f in files if f.stem.lower().startswith("before")), None)
    after = next((f for f in files if f.stem.lower().startswith("after")), None)
    if before and after:
        return before, after
    if len(files) >= 2:
        return files[0], files[1]
    return None


def _extra_positive_pairs(min_index: int = 52, covered: frozenset[str] = frozenset()) -> list[dict]:
    """Real cleanup pairs added at the Dataset root (folders 52+).

    They have no ground-truth masks, so `discover_pairs()` (which scans
    !masks_for_training) misses them — but hybrid tuning only needs the label,
    not a mask. Folders below `min_index` are skipped: those mirror the scenes
    already covered by !masks_for_training.

    `covered` = scenes `discover_pairs()` already returned. A root folder whose
    scene has since received a mask is the same pair a second time: scene 67
    was cached as both `clean_67` and `clean_extra_67`, byte-identical before
    and after (md5, 2026-09-24), and counted twice in recall.
    """
    items: list[dict] = []
    root = DEFAULT_DATASET_ROOT.parent
    if not root.exists():
        return items
    numbered = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name) >= min_index]
    for folder in sorted(numbered, key=lambda p: int(p.name)):
        if folder.name in covered:
            continue
        pair = _explicit_pair(folder)
        if pair is None:
            continue
        items.append({"id": f"clean_extra_{folder.name}", "kind": "cleaned", "label": 1,
                      "before": str(pair[0]), "after": str(pair[1])})
    return items


def _real_test_negatives() -> list[dict]:
    """Real (non-synthetic) negatives added to Dataset/!tests/FAKE_CLEANUP.

    already_clean  — the place was already clean; claiming a cleanup is false.
                     This is the case the first hybrid build got wrong (a single
                     low-confidence YOLO false positive in 'before' produced
                     100% "removal" → verdict 'cleaned').
    not_cleaned    — real pair where the litter was not removed.
    """
    items: list[dict] = []
    root = TESTS_ROOT / "FAKE_CLEANUP"
    for sub, kind in (("Already clean", "already_clean"), ("Not cleaned", "not_cleaned_real"),
                      ("Not same scene", "not_same_scene")):
        base = root / sub
        if not base.exists():
            continue
        for folder in sorted(base.iterdir()):
            if not folder.is_dir():
                continue
            pair = _explicit_pair(folder)
            if pair is None:
                continue
            items.append({"id": f"{kind}_{folder.name}", "kind": kind, "label": 0,
                          "before": str(pair[0]), "after": str(pair[1])})
    return items


def _make_framed_out(before_path, after_path, mask_path, out_path: Path) -> Path | None:
    """Crop the `after` away from where the litter was (per the GT mask).

    Simulates "shoot the after so the litter isn't in frame" — the fraud the FOV
    gate defends against. Without such negatives the gate's benefit is
    unmeasurable while its recall cost is real.

    Oprava 26.09.2026: pôvodná verzia vyrezala pás 45 % výšky a natiahla ho späť na
    celý záber, čím skreslila pomery 2.2× (a na malých snímkach aj rozmazala). Taký
    obrázok skutočný podvodník nevyrobí — len otočí fotoaparát. Skreslenie prezrádzalo
    podvrh ľuďom (stránka ľudskej základnej čiary) a mohlo uľahčovať prácu bránam
    záberu a miesta, ktoré párujú geometriu. Teraz sa berie okno s pomerom strán samotného
    záberu, s čo najmenším podielom odpadu, a zväčší sa rovnomerne — ako keby používateľ
    priblížil čistú časť scény.
    """
    after = cv2.imread(str(after_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if after is None or mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[..., 0]
    h, w = after.shape[:2]
    litter = cv2.resize((mask > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if not litter.any():
        return None
    ch, cw = h // 2, w // 2
    windows = [(y, x) for y in (0, (h - ch) // 2, h - ch) for x in (0, (w - cw) // 2, w - cw)]
    ys, xs = np.nonzero(litter)
    cy, cx = ys.mean(), xs.mean()

    def cost(window):
        y, x = window
        covered = litter[y:y + ch, x:x + cw].mean()
        # Pri zhode ďalej od ťažiska odpadu.
        distance = np.hypot(y + ch / 2 - cy, x + cw / 2 - cx) / np.hypot(h, w)
        return covered - 1e-3 * distance

    y0, x0 = min(windows, key=cost)
    crop = after[y0:y0 + ch, x0:x0 + cw]
    _atomic_imwrite(out_path, cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC))
    return out_path


def build_labeled_set(limit: int | None, n_fakes: int, n_still: int, n_partial: int,
                      n_framed: int = 12) -> list[dict]:
    pairs, _ = discover_pairs()
    if limit:
        pairs = pairs[:limit]
    items: list[dict] = []

    # Positives: cleaned dataset pairs (with GT masks) + newer root pairs (52+).
    for p in pairs:
        items.append({"id": f"clean_{p['pair_id']}", "kind": "cleaned", "label": 1,
                      "before": p["before_path"], "after": p["after_path"]})
    items.extend(_extra_positive_pairs(covered=frozenset(str(p["pair_id"]) for p in pairs)))

    # Negatives 1: self-pairs (nothing removed) — analytic zero signals.
    for p in pairs:
        items.append({"id": f"self_{p['pair_id']}", "kind": "self", "label": 0,
                      "before": p["before_path"], "after": p["before_path"]})

    # Negatives 2: "still garbage" real tests (AI_TEST folders with a real after).
    ai_test = TESTS_ROOT / "AI_TEST"
    if ai_test.exists():
        for folder in sorted(ai_test.iterdir()):
            if not folder.is_dir():
                continue
            before = next((f for f in folder.iterdir() if f.stem.lower().startswith("before")), None)
            after = next((f for f in folder.iterdir() if "still garbage" in f.name.lower()), None)
            if before and after:
                items.append({"id": f"garbage_{folder.name}", "kind": "still_garbage", "label": 0,
                              "before": str(before), "after": str(after)})

    # Negatives 3: synthetic paint-over fakes.
    for p in pairs[:n_fakes]:
        fake = _make_paintover(Path(p["before_path"]), FAKE_DIR / f"{p['pair_id']}_paintover.png")
        items.append({"id": f"paintover_{p['pair_id']}", "kind": "paintover", "label": 0,
                      "before": p["before_path"], "after": str(fake)})

    # Negatives 4: mask-based composites — trash pasted back onto the after.
    # "still_garbage_synth" (all trash) and "partial_synth" (~half) — both label 0
    # (not a valid full cleanup). Uses the GT before-mask.
    for p in pairs[:n_still]:
        out = _make_still_garbage(p["before_path"], p["after_path"], p["ground_truth_mask_path"],
                                  FAKE_DIR / f"{p['pair_id']}_stillgarbage.png", fraction=1.0)
        if out:
            items.append({"id": f"stillgarbage_{p['pair_id']}", "kind": "still_garbage", "label": 0,
                          "before": p["before_path"], "after": str(out)})
    for p in pairs[:n_partial]:
        out = _make_still_garbage(p["before_path"], p["after_path"], p["ground_truth_mask_path"],
                                  FAKE_DIR / f"{p['pair_id']}_partial.png", fraction=0.5)
        if out:
            items.append({"id": f"partial_{p['pair_id']}", "kind": "partial", "label": 0,
                          "before": p["before_path"], "after": str(out)})

    # Negatives 5: "litter framed out of the after shot" (FOV-gate target).
    for p in pairs[:n_framed]:
        out = _make_framed_out(p["before_path"], p["after_path"], p["ground_truth_mask_path"],
                               FAKE_DIR / f"{p['pair_id']}_framedout.png")
        if out:
            items.append({"id": f"framedout_{p['pair_id']}", "kind": "framed_out", "label": 0,
                          "before": p["before_path"], "after": str(out)})

    # Negatives 6: real test folders (already clean / not cleaned).
    items.extend(_real_test_negatives())

    return items


# ----------------------------------------------------------------------
# Signal extraction
# ----------------------------------------------------------------------

def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def extract_signals(items: list[dict]) -> list[dict]:
    os.environ.setdefault("LAUNCHER_PREVIEWS", "0")  # z výsledkov sa čítajú len metriky
    from launcher.runners import create_runner
    from launcher.scene_match import SceneMatcher
    from launcher.relevance import RelevanceGate
    from launcher.hybrid_signals import aligned_diff_ratio, clip_litter_delta, litter_fov_coverage

    yolo = create_runner("yolo26_seg", device="auto")
    cf = create_runner("changeformer", device="auto")
    eff = create_runner("efficientnet", device="auto")
    matcher = SceneMatcher(device="auto")
    gate = RelevanceGate(device="cpu")

    # Incremental: reuse already-extracted items from a previous run.
    cached: dict[str, dict] = {}
    if CACHE.exists():
        for r in json.loads(CACHE.read_text(encoding="utf-8")):
            if "signals" in r and "error" not in r and all(k in r["signals"] for k in REQUIRED_EXTRA):
                cached[r["id"]] = r

    out: list[dict] = []
    for i, it in enumerate(items, 1):
        rec = {**it}
        if it["id"] in cached and cached[it["id"]].get("after") == it["after"]:
            out.append(cached[it["id"]])
            print(f"[{i}/{len(items)}] {it['id']}: cached", flush=True)
            continue
        if it["kind"] == "self":
            # Identical images: nothing removed, perfect alignment, no fill.
            rec["signals"] = {k: 0.0 for k in SIGNAL_KEYS}
            rec["signals"].update({k: 0.0 for k in REQUIRED_EXTRA})
            # Identical images: perfect alignment and full field-of-view coverage.
            rec["signals"].update({"overlap": 1.0, "flat_fill": 0.0, "fov_coverage": 1.0})
            out.append(rec)
            print(f"[{i}/{len(items)}] {it['id']}: self (analytic zeros)", flush=True)
            continue
        try:
            b, a = it["before"], it["after"]
            yolo_result = yolo.analyze(b, a)
            yr = yolo_result.metrics
            bc, ac = int(yr["before_instance_count"]), int(yr["after_instance_count"])
            ba, aa = int(yr["before_mask_area_px"]), int(yr["after_mask_area_px"])
            # Ako launcher/method_scripts/hybrid.py (od 01.11.2026): úbytok z podielu plochy
            # záberu, lebo „pred“ a „po“ môžu mať rôzne rozlíšenie; pixely len pri nulovom podiele.
            br = float(yr.get("before_mask_area_ratio", 0.0))
            ar = float(yr.get("after_mask_area_ratio", 0.0))
            if br > 0:
                area_removal = _clamp01((br - ar) / br)
            else:
                area_removal = _clamp01((ba - aa) / ba) if ba > 0 else 0.0
            cfm = cf.analyze(b, a).metrics
            em = eff.analyze(b, a).metrics
            ad = aligned_diff_ratio(matcher, b, a)
            sm = matcher.match(b, a)
            ld = clip_litter_delta(gate, b, a)

            dirty_signed = float(em.get("before_dirty_prob", 0.0)) - float(em.get("after_dirty_prob", 0.0))
            clip_signed = (ld.before_litter - ld.after_litter) if ld.available else 0.0
            rec["signals"] = {
                "yolo_area_removal": area_removal,
                "yolo_count_removal": _clamp01((bc - ac) / bc) if bc > 0 else 0.0,
                "cf_change": _clamp01(float(cfm.get("change_ratio", 0.0))),
                "ad_change": _clamp01(ad.change_ratio) if ad.available else 0.0,
                "dirty_delta": _clamp01(dirty_signed),
                "clip_litter_delta": _clamp01(clip_signed),
                "overlap": _clamp01(sm.overlap_ratio if sm.available else ad.overlap_ratio),
                "flat_fill": _clamp01(ad.flat_fill_ratio) if ad.available else 0.0,
                # evidence / confidence / signed variants (for the evidence gate)
                "before_conf": float(yr.get("before_mean_confidence", 0.0)),
                "before_inst": int(bc),
                "before_area_ratio": float(yr.get("before_mask_area_ratio", 0.0)),
                "after_area_ratio": ar,
                "dirty_signed": round(dirty_signed, 4),
                "clip_signed": round(float(clip_signed), 4),
                "fov_coverage": litter_fov_coverage(
                    matcher, b, a, yolo_result.artifacts.get("before_masks")
                ),
            }
            print(f"[{i}/{len(items)}] {it['id']} ({it['kind']}): "
                  f"yolo_area={rec['signals']['yolo_area_removal']:.2f} ad={rec['signals']['ad_change']:.2f} "
                  f"cf={rec['signals']['cf_change']:.2f} flat={rec['signals']['flat_fill']:.2f}", flush=True)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{i}/{len(items)}] {it['id']}: ERROR {rec['error']}", flush=True)
        out.append(rec)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Cheap patch pass: fill signals that are quick to compute (scene match is
    # ~0.3-3 s) for records cached before the signal existed, instead of
    # re-running the whole expensive extraction.
    missing = [r for r in out if "signals" in r and "error" not in r and "same_scene" not in r["signals"]]
    if missing:
        print(f"Patching 'same_scene' for {len(missing)} cached records...", flush=True)
        for i, rec in enumerate(missing, 1):
            try:
                sm = matcher.match(rec["before"], rec["after"])
                rec["signals"]["same_scene"] = bool(sm.same_scene) if sm.available else True
                rec["signals"]["scene_inliers"] = int(sm.inliers)
            except Exception as exc:
                rec["signals"]["same_scene"] = True
                print(f"  [{i}/{len(missing)}] {rec['id']}: scene match failed ({exc})", flush=True)
            if i % 25 == 0:
                print(f"  patched {i}/{len(missing)}", flush=True)
        CACHE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    return out


# ----------------------------------------------------------------------
# Grid-search + rules
# ----------------------------------------------------------------------

def _roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _score(sig: dict, weights: dict | None = None, cfg_over: dict | None = None) -> float:
    """Score via the SHARED production fusion (launcher.hybrid_fusion.fuse).

    Tuning and production therefore cannot drift apart.
    """
    from launcher.hybrid_fusion import fuse

    over = dict(cfg_over or {})
    if weights:
        over.update({"w_yolo_area": weights.get("yolo_area", 0.5),
                     "w_dirty": weights.get("dirty", 0.3),
                     "w_clip": weights.get("clip", 0.2)})
    return fuse(sig, over).score


def _group_means(data: list[dict]) -> None:
    from collections import defaultdict
    keys = ["yolo_area_removal", "yolo_count_removal", "cf_change", "ad_change",
            "dirty_delta", "clip_litter_delta", "flat_fill", "overlap"]
    g = defaultdict(list)
    for r in data:
        g[r["kind"]].append(r["signals"])
    print("Signal means per group:")
    print(f"  {'group':>14} {'n':>3} " + " ".join(f"{k[:9]:>9}" for k in keys))
    for kind in ["cleaned", "self", "still_garbage", "partial", "paintover", "already_clean", "not_cleaned_real", "framed_out", "not_same_scene"]:
        rows = g.get(kind, [])
        if not rows:
            continue
        means = [np.mean([s.get(k, 0.0) for s in rows]) for k in keys]
        print(f"  {kind:>14} {len(rows):>3} " + " ".join(f"{m:>9.3f}" for m in means))
    print()


def search(records: list[dict]) -> None:
    data = [r for r in records if "signals" in r and "error" not in r]
    _group_means(data)

    cleaned = [r for r in data if r["kind"] == "cleaned"]
    hard_neg = [r for r in data if r["kind"] in
                NEG_KINDS]
    self_neg = [r for r in data if r["kind"] == "self"]
    print(f"Weight selection target: cleaned ({len(cleaned)}) vs HARD negatives "
          f"({len(hard_neg)}: still_garbage + paint-over). Self-pairs ({len(self_neg)}) = sanity only "
          f"(also caught upstream by dHash dedup).\n")

    hard_set = cleaned + hard_neg
    hard_labels = [r["label"] for r in hard_set]

    # --- evidence-gate diagnostics (must not reject genuine cleanups) ---
    from launcher.hybrid_fusion import FUSION_CONFIG, fuse
    gated_pos = [r for r in cleaned if fuse(r["signals"]).no_evidence]
    gated_neg = [r for r in hard_neg if fuse(r["signals"]).no_evidence]
    print(f"Evidence gate (min_conf={FUSION_CONFIG['min_before_confidence']}, "
          f"min_area={FUSION_CONFIG['min_before_area_ratio']}):")
    print(f"  rejects {len(gated_pos)}/{len(cleaned)} cleaned (FALSE rejections)"
          f" and {len(gated_neg)}/{len(hard_neg)} hard negatives (good)")
    confs = sorted(r["signals"].get("before_conf", 0.0) for r in cleaned)
    if confs:
        print(f"  cleaned before_conf: min={confs[0]:.3f} p10={confs[len(confs)//10]:.3f} "
              f"median={confs[len(confs)//2]:.3f}")
    if gated_pos:
        print(f"  falsely gated: {[(r['id'], round(r['signals'].get('before_conf', 0), 3)) for r in gated_pos][:8]}")
    print()

    steps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    combos = [c for c in itertools.product(steps, repeat=3) if abs(sum(c) - 1.0) < 1e-6]
    best = None
    for w in combos:
        weights = dict(zip(["yolo_area", "dirty", "clip"], w))
        auc = _roc_auc(hard_labels, [_score(r["signals"], weights) for r in hard_set])
        if best is None or auc > best["auc"]:
            best = {"auc": auc, "weights": weights}
    print(f"Best weights (cleaned vs {len(hard_neg)} hard negatives): {best['weights']}  AUC={best['auc']:.3f}")
    cur = {"yolo_area": FUSION_CONFIG["w_yolo_area"], "dirty": FUSION_CONFIG["w_dirty"], "clip": FUSION_CONFIG["w_clip"]}
    print(f"Current shipped weights {cur}: AUC={_roc_auc(hard_labels, [_score(r['signals'], cur) for r in hard_set]):.3f}")

    # sanity: cleaned vs trivial self-pairs
    ss = cleaned + self_neg
    print(f"Sanity cleaned-vs-self AUC = "
          f"{_roc_auc([r['label'] for r in ss], [_score(r['signals'], cur) for r in ss]):.3f} (trivial)")

    # verdict accuracy per group at the shipped thresholds
    print("\nVerdict at shipped config (share judged 'cleaned'):")
    for kind in ["cleaned", "self", "still_garbage", "partial", "paintover", "already_clean", "not_cleaned_real", "framed_out", "not_same_scene"]:
        rows = [r for r in data if r["kind"] == kind]
        if not rows:
            continue
        share = sum(1 for r in rows if fuse(r["signals"]).verdict == "cleaned") / len(rows)
        target = "should be HIGH" if kind == "cleaned" else "should be ~0"
        print(f"  {kind:>18} n={len(rows):>3}: {share * 100:5.1f} % cleaned   ({target})")

    fakes = [r for r in data if r["kind"] == "paintover"]
    if fakes:
        with_rule = [_score(r["signals"]) for r in fakes]
        no_rule = [_score({**r["signals"], "flat_fill": 0.0}) for r in fakes]
        print(f"\nPaint-over (n={len(fakes)}): mean score WITH anti-tamper={np.mean(with_rule):.3f} "
              f"vs WITHOUT={np.mean(no_rule):.3f}")


def _balanced_accuracy(pos: list[dict], neg: list[dict], cfg: dict) -> float:
    """(recall on cleaned + specificity on hard negatives) / 2, at 'cleaned' verdict."""
    from launcher.hybrid_fusion import fuse

    if not pos or not neg:
        return 0.0
    recall = sum(1 for r in pos if fuse(r["signals"], cfg).verdict == "cleaned") / len(pos)
    spec = sum(1 for r in neg if fuse(r["signals"], cfg).verdict != "cleaned") / len(neg)
    return (recall + spec) / 2


def tune(records: list[dict]) -> None:
    """Joint grid over gate thresholds, weights and verdict bands, with 5-fold CV.

    Optimises balanced accuracy (cleaned recall vs hard-negative specificity)
    rather than AUC, because what ships is a verdict, not a ranking.
    """
    from launcher.hybrid_fusion import fuse

    data = [r for r in records if "signals" in r and "error" not in r]
    pos = [r for r in data if r["kind"] == "cleaned"]
    neg = [r for r in data if r["kind"] in
           NEG_KINDS]
    print(f"Tuning on {len(pos)} cleaned vs {len(neg)} hard negatives\n")

    steps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    weight_grid = [c for c in itertools.product(steps, repeat=3) if abs(sum(c) - 1.0) < 1e-6]
    grid = []
    for (min_conf, min_area) in [(0.0, 0.0005), (0.15, 0.0005), (0.15, 0.001), (0.25, 0.001)]:
        for w in weight_grid:
            for tau in (0.15, 0.20, 0.25, 0.30, 0.35):
                for fov_min in (0.0, 0.3, 0.5):  # 0.0 = FOV gate off
                    grid.append({
                        "min_before_confidence": min_conf, "min_before_area_ratio": min_area,
                        "conf_ramp_lo": min_conf, "conf_ramp_hi": max(min_conf + 0.05, 0.55),
                        "w_yolo_area": w[0], "w_dirty": w[1], "w_clip": w[2],
                        "tau_cleaned": tau, "tau_partial": tau * 0.5,
                        "min_fov_coverage": fov_min,
                    })
    print(f"Grid size: {len(grid)} configurations")

    def fold_of(rec: str) -> int:
        return int(hashlib.md5(rec.encode()).hexdigest(), 16) % 5

    # 5-fold CV: pick best on train folds, score on the held-out fold.
    cv_scores = []
    for fold in range(5):
        tr_p = [r for r in pos if fold_of(r["id"]) != fold]
        tr_n = [r for r in neg if fold_of(r["id"]) != fold]
        te_p = [r for r in pos if fold_of(r["id"]) == fold]
        te_n = [r for r in neg if fold_of(r["id"]) == fold]
        best_cfg = max(grid, key=lambda c: _balanced_accuracy(tr_p, tr_n, c))
        cv_scores.append(_balanced_accuracy(te_p, te_n, best_cfg))
    print(f"5-fold CV balanced accuracy: mean={np.mean(cv_scores):.3f} (folds: "
          f"{', '.join(f'{s:.2f}' for s in cv_scores)})\n")

    # Final configuration tuned on everything.
    scored = sorted(((_balanced_accuracy(pos, neg, c), c) for c in grid), key=lambda x: -x[0])
    print("Top 5 configurations (balanced accuracy on all data):")
    for acc, c in scored[:5]:
        recall = sum(1 for r in pos if fuse(r["signals"], c).verdict == "cleaned") / len(pos)
        spec = sum(1 for r in neg if fuse(r["signals"], c).verdict != "cleaned") / len(neg)
        print(f"  acc={acc:.3f} (recall={recall:.2f} spec={spec:.2f}) "
              f"conf>={c['min_before_confidence']} area>={c['min_before_area_ratio']} "
              f"w=({c['w_yolo_area']:.1f},{c['w_dirty']:.1f},{c['w_clip']:.1f}) "
              f"tau={c['tau_cleaned']} fov>={c['min_fov_coverage']}")

    best = scored[0][1]
    print("\nRecommended FUSION_CONFIG overrides:")
    for k in ("min_before_confidence", "min_before_area_ratio", "conf_ramp_lo", "conf_ramp_hi",
              "w_yolo_area", "w_dirty", "w_clip", "tau_cleaned", "tau_partial", "min_fov_coverage"):
        print(f'    "{k}": {best[k]},')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "search", "tune"])
    ap.add_argument("--limit", type=int, default=None, help="limit dataset pairs (smoke)")
    ap.add_argument("--fakes", type=int, default=6, help="number of synthetic paint-over fakes")
    ap.add_argument("--still", type=int, default=18, help="mask-based 'still garbage' negatives")
    ap.add_argument("--partial", type=int, default=14, help="mask-based 'partial cleanup' negatives")
    ap.add_argument("--framed", type=int, default=12, help="'litter framed out of the after' negatives")
    args = ap.parse_args()

    if args.mode == "extract":
        items = build_labeled_set(args.limit, args.fakes, args.still, args.partial, args.framed)
        print(f"Labeled set: {len(items)} items "
              f"({sum(1 for i in items if i['label']==1)} cleaned / {sum(1 for i in items if i['label']==0)} not)")
        extract_signals(items)
        print(f"\nSaved signals cache to {CACHE}")
    else:
        if not CACHE.exists():
            raise SystemExit(f"No cache at {CACHE}; run extract first.")
        records = drop_mirrored_extras(json.loads(CACHE.read_text(encoding="utf-8")))
        (search if args.mode == "search" else tune)(records)


if __name__ == "__main__":
    main()
