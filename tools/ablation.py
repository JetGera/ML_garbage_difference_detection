"""Ablation of the hybrid: what does each signal and each gate actually buy?

Runs entirely on the cached signals (no GPU): every variant re-scores the same
labeled set through the shared fusion with one component disabled.

Each signal is ablated *twice*, because "drop the weight" and "drop the weight
and re-calibrate the rest" answer different questions and can disagree sharply:

  drop    -- w=0, the other weights untouched. What the signal contributes.
  renorm  -- w=0, the rest rescaled to the original sum. What is lost that the
             other signals cannot recover. A signal that scores 0 here and
             non-0 above is redundant, not useless.

`flips` counts pairs whose binary cleaned / not-cleaned decision moved. Balanced
accuracy can stay flat while decisions churn underneath it (gains on one class
cancelling losses on the other), so a 0.000 delta alone must not be read as
"this component does nothing".

    python tools/ablation.py            # table to stdout + JSON next to the cache
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from launcher.hybrid_fusion import FUSION_CONFIG, fuse  # noqa: E402
from hybrid_population import NEG_KINDS, photo_population  # noqa: E402

# Rovnaké prebitie ako v eval_hybrid.py — obe musia čítať tú istú cache,
# inak by ablácia hodnotila iný beh než extrakcia. Viď poznámku tam.
# Poradie: argument príkazového riadka > premenná prostredia > východisková cesta.
# Po klastrových behoch sú signály uložené zvlášť pre každý model, takže cesta sa
# zadáva; výstup ide vždy vedľa vstupu, aby sa ablácie dvoch modelov neprepísali.
DEFAULT_CACHE = _PROJEKT / "results" / "signals_v55" / "signals_p16full0_v55.json"


def resolve_cache() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    override = os.environ.get("HYBRID_SIGNALS_CACHE")
    return Path(override) if override else DEFAULT_CACHE


def score_set(pos, neg, cfg=None, patch=None):
    """recall / specificity / balanced accuracy + the per-pair decisions."""
    def sig(rec):
        s = dict(rec["signals"])
        if patch:
            s.update(patch)
        return s

    hit = [fuse(sig(r), cfg).verdict == "cleaned" for r in pos]
    miss = [fuse(sig(r), cfg).verdict == "cleaned" for r in neg]
    recall = sum(hit) / len(pos)
    spec = 1 - sum(miss) / len(neg)
    return recall, spec, (recall + spec) / 2, hit + miss


def dropped(drop: str, renorm: bool) -> dict:
    """Zero one signal weight, optionally rescaling the rest to the original sum."""
    weights = {k: FUSION_CONFIG[k] for k in ("w_yolo_area", "w_dirty", "w_clip")}
    total = sum(weights.values())
    weights[drop] = 0.0
    rest = sum(weights.values())
    if renorm and rest > 0:
        weights = {k: v * total / rest for k, v in weights.items()}
    return weights


def main() -> None:
    cache = resolve_cache()
    out = cache.with_name(cache.stem + "_ablation.json")
    population, _, note = photo_population(json.loads(cache.read_text(encoding="utf-8")))
    data = [r for r in population if "signals" in r and "error" not in r]
    pos = [r for r in data if r["kind"] == "cleaned"]
    neg = [r for r in data if r["kind"] in NEG_KINDS]
    base = score_set(pos, neg)
    base_dec = base[3]
    print(f"Ablation on {len(pos)} cleanups vs {len(neg)} hard negatives")
    print(f"{note}\n")
    print(f"{'variant':<34} {'recall':>7} {'spec':>7} {'balanced':>9} {'d_bal':>7} {'flips':>6}")
    print(f"{'full hybrid (shipped)':<34} {base[0]:7.3f} {base[1]:7.3f} {base[2]:9.3f} {'-':>7} {'-':>6}")

    rows = {"full": {"recall": base[0], "spec": base[1], "balanced": base[2]}}

    def emit(key, label, cfg=None, patch=None):
        r, s, b, dec = score_set(pos, neg, cfg=cfg, patch=patch)
        flips = sum(1 for a, c in zip(dec, base_dec) if a != c)
        rows[key] = {"recall": r, "spec": s, "balanced": b, "flips": flips}
        print(f"{label:<34} {r:7.3f} {s:7.3f} {b:9.3f} {b-base[2]:+7.3f} {flips:6d}")

    print("\n-- signals removed outright (other weights untouched) --")
    for drop, label in (("w_yolo_area", "without YOLO area removal"),
                        ("w_dirty", "without EfficientNet dirtiness"),
                        ("w_clip", "without CLIP litter delta")):
        emit(drop, label, cfg=dropped(drop, renorm=False))

    print("\n-- same, with the remaining weights re-normalised --")
    for drop, label in (("w_yolo_area", "without YOLO area removal"),
                        ("w_dirty", "without EfficientNet dirtiness"),
                        ("w_clip", "without CLIP litter delta")):
        emit(drop + "__renorm", label, cfg=dropped(drop, renorm=True))

    print("\n-- gates disabled --")
    gate_variants = [
        ("without evidence gate", {"min_before_confidence": 0.0, "min_before_area_ratio": 0.0,
                                   "min_before_instances": 0}, None),
        ("without confidence ramp", {"conf_ramp_hi": FUSION_CONFIG["conf_ramp_lo"]}, None),
        ("without field-of-view gate", {"min_fov_coverage": 0.0}, {"fov_coverage": 1.0}),
        ("without same-location gate", None, {"same_scene": True}),
        ("without anti-tamper veto", {"flat_fill_veto_threshold": 1.1}, None),
    ]
    for label, cfg, patch in gate_variants:
        emit(label, label, cfg=cfg, patch=patch)

    # Which negatives does each gate stop on its own?
    print("\n-- negatives stopped by each gate (of those it fires on) --")
    from collections import Counter
    fired = Counter()
    for r in neg:
        f = fuse(r["signals"])
        if f.scene_mismatch:
            fired["same-location gate"] += 1
        elif f.no_evidence:
            fired["evidence gate"] += 1
        elif f.out_of_frame:
            fired["field-of-view gate"] += 1
        elif f.suspected_tampering:
            fired["anti-tamper veto"] += 1
    for k, v in fired.most_common():
        print(f"  {k:<32} {v:>3}/{len(neg)}")

    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
