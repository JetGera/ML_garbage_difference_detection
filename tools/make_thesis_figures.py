"""Generate the figures for the thesis into thesis/figures/.

Charts are vector PDF (the thesis class already loads graphicx), photo
composites are PNG. Single-hue emphasis rather than a categorical palette:
each chart shows one series, so identity never rides on colour — the winning
bar is simply a darker step of the same hue, which also survives greyscale
printing.

    python tools/make_thesis_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
FIGURES = _PROJEKT.parent.parent / "thesis" / "figures"
sys.path.insert(0, str(_PROJEKT)); sys.path.insert(0, str(_PROJEKT / "metrics"))

INK = "#1d2320"
MUTED = "#8a938a"
ACCENT = "#2e6b3e"
ACCENT_SOFT = "#a9c6b0"
GRID = "#dfe4de"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.dpi": 150,
})

# Detector results of the frozen configuration (27.09.2026), from per-pair JSON — never
# typed in. First bar: all 55 annotated pairs, one finished model (`eval_cv`; 45 of the
# pairs come from scenes the tile models trained on). Second bar: scene-level
# cross-validation of the same recipe — every pair scored by a fold model that never saw
# its scene (P24 shipped, P26 original, P27 research recipe). The earlier second
# bar ("10 pairs from validation scenes") is gone: the original model was trained on a
# different scene split and had seen 8 of those 10 scenes.
_FREEZE = _PROJEKT / "results" / "freeze" / "masks"
_CV = _PROJEKT / "results" / "cv"
DETECTOR_RUNS = [
    ("YOLO26-seg s BePLi (predvolený)", _FREEZE / "p16_full_s0_fz.json", _CV / "scene_cv_p16.json"),
    ("YOLO26-seg bez BePLi", _FREEZE / "p4_mix_s0_fz.json", _CV / "scene_cv.json"),
    ("YOLO26-seg, pôvodný", _FREEZE / "yolo26m_seg_custom_oldfilters.json",
     _CV / "scene_cv_orig_old.json"),
]
# Change detection has no per-pair JSON locally; values from experiments.md
# (2026-09-17, P9, eval_cv on the same 55 pairs).
CHANGE_DETECTION = [
    ("ChangeFormer (dotrénovaný)", 0.2196),
    ("Siamese U-Net (dotrénovaný)", 0.0288),
]


def _mean_iou(path: Path) -> float:
    entries = [e for e in json.loads(path.read_text(encoding="utf-8"))["methods"][0]["entries"]
               if e.get("pixel_metrics")]
    return float(np.mean([e["pixel_metrics"]["iou"] for e in entries]))


def _cv_iou(path: Path | None):
    if path is None or not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["held_out"])


def fig_method_comparison() -> Path:
    """IoU of one finished model on all 55 pairs vs the scene-level cross-validation."""
    rows = [(label, _mean_iou(path), _cv_iou(cv)) for label, path, cv in DETECTOR_RUNS]
    rows += [(label, value, None) for label, value in CHANGE_DETECTION]
    rows = rows[::-1]

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    y = np.arange(len(rows))
    h = 0.38
    labelled = set()
    for i, (label, all_v, cv_v) in enumerate(rows):
        ax.barh(i + h / 2, all_v, height=h, color=ACCENT,
                label=None if "all" in labelled else "jeden model, všetkých 55 dvojíc")
        labelled.add("all")
        ax.text(all_v + 0.006, i + h / 2, f"{all_v:.3f}", va="center", ha="left",
                fontsize=7.8, color=INK)
        if cv_v is not None:
            ax.barh(i - h / 2, cv_v, height=h, color=ACCENT_SOFT,
                    label=None if "cv" in labelled else "krížová validácia po scénach")
            labelled.add("cv")
            ax.text(cv_v + 0.006, i - h / 2, f"{cv_v:.3f}", va="center", ha="left",
                    fontsize=7.8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("IoU voči ručnej maske odpadu")
    ax.set_xlim(0, 0.78)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=7.8)
    fig.tight_layout()
    out = FIGURES / "method-comparison.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def fig_ablation() -> Path:
    # Default detector, photo population, cross-validation signals (tools/ablation.py on
    # signals_p28cv16_all.json). Since P37 the shipped EfficientNet was trained on crops of
    # these very pairs, so the seen-scene cache would overstate its contribution.
    data = json.loads((_PROJEKT / "results/signals_cv/signals_p28cv16_all_ablation.json")
                      .read_text(encoding="utf-8"))
    base = data["full"]["balanced"]
    labels = [
        ("w_yolo_area", "bez úbytku plochy (YOLO)"),
        ("w_dirty", "bez znečistenia (EfficientNet)"),
        ("w_clip", "bez signálu CLIP"),
        ("without anti-tamper veto", "bez kontroly jednoliatej výplne"),
        ("without field-of-view gate", "bez kontroly záberu"),
        ("without same-location gate", "bez kontroly miesta"),
        ("without confidence ramp", "bez váženia istoty"),
        ("without evidence gate", "bez kontroly prítomnosti odpadu"),
    ]
    rows = [(lab, data[key]["balanced"] - base) for key, lab in labels if key in data]
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    deltas = [r[1] for r in rows]
    colors = [ACCENT if d < -0.02 else ACCENT_SOFT if d < 0 else MUTED for d in deltas]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bars = ax.barh(names, deltas, color=colors, height=0.62)
    for bar, d in zip(bars, deltas):
        off = -0.0025 if d < 0 else 0.0025
        ax.text(d + off, bar.get_y() + bar.get_height() / 2, f"{d:+.3f}",
                va="center", ha="right" if d < 0 else "left", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK, linewidth=1.0)
    ax.set_xlabel("zmena vyváženej presnosti po odobratí komponentu")
    ax.set_xlim(min(deltas) * 1.35, max(0.012, max(deltas) * 3))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    out = FIGURES / "ablation.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def _box(ax, x, y, w, h, title, lines=(), fill="#ffffff", edge=None, dashed=False,
         title_size=9.0, body_size=7.6):
    """Rounded node for the schematic figures. (x, y) is the top-left corner."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(
        (x, y - h), w, h, boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=1.1, facecolor=fill, edgecolor=edge or GRID,
        linestyle=(0, (3, 2)) if dashed else "solid", zorder=2))
    ty = y - 3.6
    ax.text(x + 3, ty, title, fontsize=title_size, color=INK, weight="bold",
            va="center", ha="left", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + 3, ty - 4.6 - i * 3.9, line, fontsize=body_size, color=MUTED,
                va="center", ha="left", zorder=3)


def _arrow(ax, xy_from, xy_to, label=None, color=None, side="right", size=7.2):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(
        xy_from, xy_to, arrowstyle="-|>", mutation_scale=9,
        linewidth=1.1, color=color or MUTED, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        mx, my = (xy_from[0] + xy_to[0]) / 2, (xy_from[1] + xy_to[1]) / 2
        ax.text(mx + (1.6 if side == "right" else -1.6), my, label, fontsize=size,
                color=MUTED, va="center", ha="left" if side == "right" else "right")


def _schematic_axes(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def fig_architecture() -> Path:
    """Running system: phone -> gateway -> ML service, plus Firebase beside the gateway."""
    fig, ax = _schematic_axes((6.4, 5.9))

    _box(ax, 3, 99, 94, 17, "Mobilná aplikácia  ·  React Native + Expo", [
        "kamera s predlohou  ·  rozpracované upratovanie v zariadení  ·  poloha",
        "prihlásenie cez Firebase Authentication  →  ID token v požiadavkách na body",
    ])
    _arrow(ax, (30, 82), (30, 72), "fotografie (multipart), JSON + ID token", side="left")
    _arrow(ax, (82, 82), (82, 72), "čítanie podľa pravidiel")

    _box(ax, 3, 72, 58, 31, "Aplikačný server  ·  Node.js + Express  ·  :5000", [
        "/api/check-before, /api/precheck  ·  rýchle kontroly",
        "/api/analyze-cleanup  ·  odtlačky, token analýzy",
        "/api/finalize-cleanup  ·  ID token, poloha, duplicity",
        "/api/rewards/claim  ·  míňanie bodov v transakcii",
        "media/  ·  fotografie upratovaní",
    ])
    _box(ax, 65, 72, 32, 31, "Firebase", [
        "Authentication",
        "Firestore:",
        "users, cleanups,",
        "leaderboardEvents,",
        "publicCleanups,",
        "imageFingerprints, rewards",
    ], fill="#f4f7f4")
    _arrow(ax, (61, 56), (65, 56), "")
    ax.text(63, 52.6, "Admin", fontsize=6.4, color=MUTED, ha="center", va="center")
    ax.text(63, 50.2, "SDK", fontsize=6.4, color=MUTED, ha="center", va="center")

    _arrow(ax, (22, 41), (22, 33), "REST", side="left")
    _arrow(ax, (42, 33), (42, 41), "verdikt, skóre, dôvody, náhľad")

    _box(ax, 3, 33, 94, 32, "Analytická služba  ·  Python + FastAPI  ·  :8000", [
        "/api/v1/check-before  ·  je na fotografii pred odpad?",
        "/api/v1/precheck-pair  ·  kvalita, relevancia, miesto, uhol záberu",
        "/api/v1/analyze-pair  ·  relevancia, zhoda miesta, hybridný overovač",
    ], edge=ACCENT)

    for i, (name, role) in enumerate([
        ("YOLO26-seg", "segmentácia"), ("EfficientNet-B2", "znečistenie"),
        ("CLIP ViT-B/32", "relevancia"), ("LoFTR", "zhoda miesta"),
    ]):
        _box(ax, 5 + i * 22.6, 13.5, 20.6, 10, name, [role], fill="#f4f7f4",
             title_size=7.6, body_size=6.9)

    fig.tight_layout(pad=0.2)
    out = FIGURES / "architecture.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def _cascade_counts():
    """Where each pair of the labeled set actually stops. Computed, never typed in.

    Shipped detector (`p4_mix_s0`), photo population from tools/hybrid_population.py
    (no self-pairs, duplicates, copies or generated "after" photos).
    """
    sys.path.insert(0, str(_PROJEKT / "launcher")); sys.path.insert(0, str(_PROJEKT / "tools"))
    from launcher.hybrid_fusion import fuse
    from hybrid_population import NEG_KINDS, photo_population

    cache = _PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
    population, _, _ = photo_population(json.loads(cache.read_text(encoding="utf-8")))
    data = [r for r in population if "signals" in r and "error" not in r]
    stages = ["location", "evidence", "fov", "tamper", "tau", "passed"]

    def tally(rows):
        out = dict.fromkeys(stages, 0)
        for r in rows:
            f = fuse(r["signals"])
            if f.scene_mismatch:               out["location"] += 1
            elif f.no_evidence:                out["evidence"] += 1
            elif f.out_of_frame:               out["fov"] += 1
            elif f.suspected_tampering and f.verdict != "cleaned":
                out["tamper"] += 1
            elif f.verdict != "cleaned":       out["tau"] += 1
            else:                              out["passed"] += 1
        return out

    return (tally([r for r in data if r["kind"] == "cleaned"]),
            tally([r for r in data if r["kind"] in NEG_KINDS]))


def fig_gate_cascade() -> Path:
    """The decision cascade, annotated with what each stage stops and what it costs."""
    sys.path.insert(0, str(_PROJEKT / "launcher"))
    from launcher.hybrid_fusion import FUSION_CONFIG
    pos, neg = _cascade_counts()
    n_pos, n_neg = sum(pos.values()), sum(neg.values())

    fig, ax = _schematic_axes((6.2, 5.2))
    ax.text(50, 99, f"{n_pos + n_neg} hodnotených párov "
                    f"({n_pos} skutočných upratovaní, {n_neg} podvrhov)",
            fontsize=8.4, color=INK, ha="center", va="top")

    # (key, title, subtitle, is_gate) — accent outline marks an anti-fraud gate,
    # grey fill the scoring path. Stage 6 stops pairs but is a threshold, not a gate.
    stages = [
        ("location", "1 · Zhoda miesta", "LoFTR, druhý názor SIFT", True),
        ("evidence", "2 · Prítomnosť odpadu", "je na fotke PRED vôbec odpad?", True),
        ("fov", "3 · Kontrola záberu", "vidno na fotke PO to isté miesto?", True),
        (None, "4 · Vážené skóre",
         "0.30 úbytok plochy + 0.50 znečistenie + 0.20 CLIP", False),
        ("tamper", "5 · Jednoliata výplň", "prekrytie plochou farbou → skóre ×0.15", True),
        ("tau", f"6 · Prah  τ = {FUSION_CONFIG['tau_cleaned']:g}", "pod prahom: neupratané / čiastočne upratané", False),
    ]

    top, height, gap = 92.0, 11.0, 2.2
    for i, (key, title, sub, is_gate) in enumerate(stages):
        y = top - i * (height + gap)
        _box(ax, 5, y, 58, height, title, [sub],
             edge=ACCENT if is_gate else GRID,
             fill="#ffffff" if is_gate else "#f4f7f4",
             title_size=8.4, body_size=7.2)
        if i < len(stages) - 1:
            _arrow(ax, (34, y - height), (34, y - height - gap))
        if key is not None:
            ymid = y - height / 2
            _arrow(ax, (63, ymid), (69, ymid), color=ACCENT)
            ax.text(70.5, ymid + 1.9, f"vylúči {neg[key]} podvrhov", fontsize=7.4,
                    color=ACCENT, va="center", ha="left", weight="bold")
            ax.text(70.5, ymid - 1.9,
                    "bez straty upratovaní" if pos[key] == 0
                    else f"stojí {pos[key]} upratovaní", fontsize=7.4,
                    color=MUTED, va="center", ha="left")

    y_end = top - (len(stages) - 1) * (height + gap) - height
    _arrow(ax, (34, y_end), (34, y_end - gap))
    _box(ax, 5, y_end - gap, 58, height, "Výsledok „upratané“",
         [f"{pos['passed']} správnych  ·  {neg['passed']} falošných "
          f"(špecificita {1 - neg['passed'] / n_neg:.3f})"],
         edge=ACCENT, fill="#eef4ef", title_size=8.4, body_size=7.2)

    fig.tight_layout(pad=0.2)
    out = FIGURES / "gate-cascade.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def _panel(img, title, width=380):
    h, w = img.shape[:2]
    scale = width / w
    img = cv2.resize(img, (width, int(h * scale)))
    bar = np.full((26, width, 3), 22, np.uint8)
    cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def fig_qualitative(pair_ids=("2", "16", "21")) -> Path:
    from extract_method_metrics import discover_pairs
    pairs = {p["pair_id"]: p for p in discover_pairs()[0]}
    rows = []
    for pid in pair_ids:
        p = pairs.get(pid)
        if p is None:
            continue
        before = cv2.imread(p["before_path"]); after = cv2.imread(p["after_path"])
        gt = cv2.imread(p["ground_truth_mask_path"], cv2.IMREAD_GRAYSCALE)
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = cv2.resize(gt, (before.shape[1], before.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay = before.copy()
        overlay[gt > 0] = (0.35 * overlay[gt > 0] + 0.65 * np.array([60, 190, 60])).astype(np.uint8)
        h = min(before.shape[0], after.shape[0])
        # cv2.putText (Hershey) renders ASCII only — no Slovak diacritics, no Cyrillic.
        panels = [_panel(before, f"scena {pid} - pred"), _panel(after, "po"),
                  _panel(overlay, "rucna maska (GT)")]
        height = min(p.shape[0] for p in panels)
        rows.append(np.hstack([p[:height] for p in panels]))
    width = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :width] for r in rows])
    out = FIGURES / "qualitative-examples.png"
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return out


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fn in (fig_method_comparison, fig_ablation, fig_architecture,
               fig_gate_cascade, fig_qualitative):
        try:
            print("wrote", fn())
        except Exception as exc:
            print(f"{fn.__name__} failed: {type(exc).__name__}: {exc}")
