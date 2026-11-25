"""Shared fusion logic for the hybrid cleanup score.

Used by BOTH the production runner (`method_scripts/hybrid.py`) and the tuning
harness (`tools/eval_hybrid.py`) so the tuned configuration is exactly what
runs in the app — no drift between "what we measured" and "what we ship".

Design (see AI/hybrid_plan.md):
  1. Evidence gate — relative removal is meaningless without credible litter in
     `before`. A single low-confidence detection must not yield "100% removed".
     (Real failure: an already-clean concrete pair scored "cleaned 50/100" from
     one 0.126-confidence false positive that simply wasn't re-detected.)
  2. Confidence weighting — the YOLO removal term is scaled by how credible the
     `before` detections were.
  3. Corroboration + signed deltas — holistic signals (EfficientNet dirtiness,
     CLIP litter) may both add AND subtract; a "cleaned" verdict may not rest on
     the detector alone when the holistic signals show no improvement at all.
  4. Anti-tamper veto — a flat-filled change region (paint-over) cannot count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Tuned by tools/eval_hybrid.py on 67 cleaned vs 46 hard negatives
# (5-fold CV balanced accuracy 0.767; on all data 0.815 = recall 0.76 / spec 0.87).
FUSION_CONFIG = {
    # --- fusion weights (joint grid search) ---
    # EfficientNet dirtiness came out the strongest single signal, slightly
    # ahead of the detector — the detector alone is fooled by false positives.
    #
    # НЕ переподбирать под каждую новую модель детектора. 17.09.2026 подбор был
    # прогнан для семи разных весов детектора, и "оптимум" оказался неустойчив:
    # yolo_area гулял от 0.1 до 1.0, clip от 0.0 до 0.6. Решающая улика — два
    # прогона ОДНОЙ конфигурации, отличающиеся только сидом: p2_c6_s0 дал
    # оптимум (0.1, 0.3, 0.6), p2_c6_s1 — (0.4, 0.0, 0.6). Перебор по сетке на
    # 67 положительных и 62 отрицательных примерах подгоняется под шум.
    # Выигрыш "оптимума" над этими значениями: в среднем 0.020 AUC (0.004-0.036),
    # то есть меньше, чем разброс между сидами самого детектора.
    "w_yolo_area": 0.3,
    "w_dirty": 0.5,
    "w_clip": 0.2,
    # Change-detection term. Kept at 0: measured AUC < 0.5 for separating real
    # cleanups from hard negatives — it answers "did the scene change", and a
    # scene changes just as much when litter is pasted back or the framing
    # moves. The weight exists so the term can be re-enabled if a better change
    # signal earns it (see the aligned-input re-check in experiments.md).
    "w_change": 0.0,

    # --- (1) evidence gate: credible litter in `before` ---
    # Thresholds swept against the data: min_area 0.004 was rejecting 27% of
    # genuine cleanups (small litter), 0.0005 keeps 91% while still rejecting
    # 12.5% of negatives. min_conf 0.15 costs nothing measurable and catches the
    # observed false positive (an already-clean pair whose only "litter" was a
    # 0.126-confidence stain). Above 0.15 the gate buys no extra specificity.
    "min_before_instances": 1,
    "min_before_confidence": 0.15,
    "min_before_area_ratio": 0.0005,
    # Uverená malá nález: keď je detektor na snímke „pred" veľmi istý, stačí menšia
    # plocha. Dôvod: scény, kde je odpad LEN drobný (ohorky), brána odmietala pri istote
    # 0.89-0.96 len kvôli ploche 0.00023-0.00048 (scény 19, 44#2, 45) — skutočné
    # upratovanie dostalo „neupratané". Zapnuté 26.09.2026: na keši signálov (131 párov)
    # opraví clean_19 a clean_44#2 a nepokazí ani jeden negatív — vrátane still_garbage,
    # partial a framed_out s tou istou snímkou „pred". Výsledok je rovnaký na celej mriežke
    # istota 0.70-0.85 × plocha 0.0001-0.0002; zvolený je stred. Vyvážená 0.829 -> 0.844.
    "confident_before_confidence": 0.80,
    "confident_min_area_ratio": 0.0002,

    # --- (2) confidence ramp for the YOLO removal term ---
    "conf_ramp_lo": 0.15,
    "conf_ramp_hi": 0.55,

    # --- (3) corroboration + worsening ---
    # NOTE: at the tuned operating point the cap does not bind (cap > tau), so
    # it is currently inert. A binding cap (0.14) would trade recall 0.76→0.70
    # for specificity 0.87→0.91 — kept non-binding because balanced accuracy is
    # worse (0.807 vs 0.815). Revisit if false "cleaned" proves more costly.
    "corroboration_min": 0.03,
    "uncorroborated_cap": 0.30,
    "worsened_threshold": -0.05,   # holistic says it got dirtier
    "worsened_factor": 0.5,
    # Opačný prípad: detektor na fotografii „po“ stále vidí väčšinu odpadu, celkový
    # vzhľad sa však zlepšil (scéna 14: „pred“ zamračené, „po“ na slnku, EfficientNet
    # +0.91 pri nulovom úbytku plochy). Holistické príznaky samy výsledok nenesú.
    # None = vypnuté (AI/experiments.md, 2026-10-26).
    "detector_contradiction_max_removal": None,
    "detector_contradiction_cap": 0.10,

    # --- (4) anti-tamper ---
    "flat_fill_veto_threshold": 0.5,
    "veto_factor": 0.15,
    # Copy-move (launcher/copymove.py): the area where the litter was is covered by
    # a copy of another part of the same frame. Size of the largest group of
    # self-matches with one end in that area; None = signal not computed, veto off.
    # Zapnuté 26.10.2026 (AI/experiments.md): na 123 pároch bez zmeny rozhodnutí,
    # vlastné fotografie majú v oblasti odpadu skupinu najviac 1, internetové najviac 4
    # (okrem extra_64: 36 — logo zdroja odstránené pečiatkou pri príprave dát). Prechádzajúce útoky patch 8/20 → 5/20,
    # generované „po“ 6/6 → 3/6. Prah 8 leží medzi 4 a najmenším zachyteným útokom 10.
    "copymove_veto_min_group": 8,

    # Detector input only: lightness of `after` matched to `before`
    # (hybrid_signals.match_brightness). None = off; "lab_mean" | "lab_hist".
    "after_brightness_match": None,

    # --- (5) field-of-view gate ---
    # If the "after" photo does not actually show where the litter was, the
    # disappearance proves nothing (and is an easy way to fake a cleanup).
    # Below the threshold the pair is "cannot assess"; above it, the detector
    # term is scaled by the share that is genuinely verifiable.
    "min_fov_coverage": 0.5,

    # --- verdict bands ---
    # 25.10.2026 zvýšené podľa syntetickej kalibrácie (tools/calibrate_partial.py,
    # experiments.md): skóre 0.125 / 0.265 zodpovedá ~25 / ~75 % odstráneného odpadu.
    # Pôvodne 0.15 / 0.075 — vtedy „upratané“ znamenalo už ~35 % odstráneného.
    # Cena na 123 pároch (p16): recall 0.766 → 0.719, špecificita 0.949 → 0.966,
    # vyvážená 0.857 → 0.842; poctivé upratanie pod prahom dostane „čiastočne“, nie nulu.
    "tau_cleaned": 0.265,
    "tau_partial": 0.125,
}


@dataclass
class FusionResult:
    score: float
    verdict: str                      # cleaned | partially_cleaned | not_cleaned
    scene_mismatch: bool = False      # before/after are different places
    no_evidence: bool = False         # no credible litter in `before`
    suspected_tampering: bool = False
    uncorroborated: bool = False      # detector alone, holistic signals flat
    worsened: bool = False
    out_of_frame: bool = False        # `after` does not show where the litter was
    conf_factor: float = 1.0
    reasons: list[str] = field(default_factory=list)


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def before_evidence_credible(inst: int, conf: float, area_ratio: float, cfg: dict | None = None) -> bool:
    """Evidence gate (1): is there credible litter in `before`?

    Shared by `fuse` and the API's `/check-before`, so a frame the user is told
    to retake is exactly a frame the verdict would reject — the endpoint used to
    copy the thresholds and missed the confident-small rule.
    """
    c = {**FUSION_CONFIG, **(cfg or {})}
    min_area = float(c["min_before_area_ratio"])
    if conf >= float(c.get("confident_before_confidence", 1.01)):
        min_area = min(min_area, float(c.get("confident_min_area_ratio", min_area)))
    return (
        inst >= int(c["min_before_instances"])
        and conf >= float(c["min_before_confidence"])
        and area_ratio >= min_area
    )


def fuse(sig: dict, cfg: dict | None = None) -> FusionResult:
    """Fuse signals into a cleanup score + verdict.

    Expected keys in `sig` (missing → treated as 0):
      yolo_area_removal, before_inst, before_conf, before_area_ratio,
      dirty_signed, clip_signed, flat_fill
    """
    c = {**FUSION_CONFIG, **(cfg or {})}
    g = lambda k: float(sig.get(k, 0.0) or 0.0)  # noqa: E731

    yolo_area = _clamp01(g("yolo_area_removal"))
    before_inst = int(sig.get("before_inst", 0) or 0)
    before_conf = g("before_conf")
    before_area_ratio = g("before_area_ratio")
    dirty = g("dirty_signed")
    clip = g("clip_signed")
    flat_fill = _clamp01(g("flat_fill"))

    reasons: list[str] = []

    # (0) Same-location gate. A "clean" photo of a *different* place satisfies
    # every removal signal at once (nothing detected, scene looks cleaner), so
    # this has to be checked before anything else. The API applies the same
    # check upstream for all methods; doing it here keeps the runner correct on
    # its own (GUI / direct calls bypass the API gates).
    # Missing signal → True (no gating), so older caches stay valid.
    if sig.get("same_scene") is False:
        reasons.append(
            "Fotografie pred a po nie sú z toho istého miesta – upratanie nie je možné overiť."
        )
        return FusionResult(score=0.0, verdict="not_cleaned", scene_mismatch=True,
                            conf_factor=0.0, reasons=reasons)

    # (1) Evidence gate.
    if not before_evidence_credible(before_inst, before_conf, before_area_ratio, c):
        reasons.append(
            "Na fotografii pred čistením nebol spoľahlivo rozpoznaný odpad, "
            "takže upratanie nie je možné potvrdiť."
        )
        return FusionResult(score=0.0, verdict="not_cleaned", no_evidence=True,
                            conf_factor=0.0, reasons=reasons)

    # (5) Field-of-view gate: is the litter area even visible in `after`?
    # Missing KEY (older caches, other methods) → 1.0, i.e. no gating.
    # Key present but None = the pair could not be aligned, so whether `after` shows
    # the litter area is unknown. That used to fall through as "fully visible": a
    # 2x zoom on the clean part of the scene (framed-out fake) kept the place
    # recognisable to the same-location gate but broke the alignment, and passed as
    # "cleaned" for every detector — as did one already-clean pair. Every honest
    # cleanup with a failed alignment was already stopped by the same-location gate,
    # so failing closed here cost no genuine cleanup on the evaluation set
    # (AI/experiments.md, 2026-09-26). "Could not verify" is not "verified".
    if "fov_coverage" in sig and sig.get("fov_coverage") is None:
        fov = 0.0
    else:
        fov = _clamp01(float(sig.get("fov_coverage", 1.0) if sig.get("fov_coverage") is not None else 1.0))
    if fov < float(c["min_fov_coverage"]):
        reasons.append(
            "Fotografia po čistení nezachytáva miesto, kde bol odpad – "
            "odfoťte rovnaký výrez, inak upratanie nie je možné overiť."
        )
        return FusionResult(score=0.0, verdict="not_cleaned", out_of_frame=True,
                            conf_factor=0.0, reasons=reasons)

    # (2) Confidence ramp on the detector term.
    lo, hi = float(c["conf_ramp_lo"]), float(c["conf_ramp_hi"])
    conf_factor = _clamp01((before_conf - lo) / max(hi - lo, 1e-6)) if hi > lo else 1.0
    conf_factor = 0.5 + 0.5 * conf_factor  # weak evidence still counts, but halved

    # (3) Weighted sum with signed holistic terms (only improvements add).
    # The detector term is additionally scaled by the verifiable share (fov).
    score = (
        float(c["w_yolo_area"]) * yolo_area * conf_factor * fov
        + float(c["w_dirty"]) * max(0.0, dirty)
        + float(c["w_clip"]) * max(0.0, clip)
        + float(c["w_change"]) * _clamp01(g("change_signal"))
    )

    holistic_best = max(dirty, clip)
    uncorroborated = holistic_best < float(c["corroboration_min"])
    if uncorroborated:
        score = min(score, float(c["uncorroborated_cap"]))
        reasons.append(
            "Celkový vzhľad miesta sa nezlepšil, hoci detektor hlási úbytok odpadu – "
            "výsledok je potrebné overiť."
        )

    worsened = dirty < float(c["worsened_threshold"])
    if worsened:
        score *= float(c["worsened_factor"])
        reasons.append("Miesto po zásahu pôsobí špinavšie ako predtým.")

    contradiction_max = c.get("detector_contradiction_max_removal")
    if contradiction_max is not None and yolo_area < float(contradiction_max):
        score = min(score, float(c["detector_contradiction_cap"]))
        reasons.append("Na fotografii po čistení je stále väčšina odpadu z fotografie pred čistením.")

    # (4) Anti-tamper veto.
    suspected = flat_fill > float(c["flat_fill_veto_threshold"])
    if suspected:
        score *= float(c["veto_factor"])
        reasons.insert(0, "Podozrenie na manipuláciu: zmenená oblasť je neprirodzene "
                          "jednoliata (možné prekreslenie fotografie).")
    copymove_min = c.get("copymove_veto_min_group")
    if (copymove_min is not None and not suspected
            and int(sig.get("copymove_group", 0) or 0) >= int(copymove_min)):
        suspected = True
        score *= float(c["veto_factor"])
        reasons.insert(0, "Podozrenie na manipuláciu: miesto, kde bol odpad, prekrýva "
                          "kópia inej časti tej istej fotografie.")

    score = _clamp01(score)
    # A vetoed pair is always "not cleaned". The ×0.15 alone kept a loophole: a raw
    # score ≥ 0.834 would still land in "partially cleaned" (0.125 ≤ s < 0.265) and
    # earn 40–70 quality points for a suspected manipulation. Over all 32 529 cached
    # evaluations (938 vetoed) no vetoed pair ever ended above "not cleaned", so
    # published verdicts are unchanged (AI/experiments.md, 08.11.2026). The reduced
    # score is kept for the conformal/ablation tools, which work with scores.
    if suspected:
        verdict = "not_cleaned"
    elif score >= float(c["tau_cleaned"]):
        verdict = "cleaned"
    elif score >= float(c["tau_partial"]):
        verdict = "partially_cleaned"
    else:
        verdict = "not_cleaned"

    reasons.append(f"Úbytok plochy odpadu (detektor): {yolo_area * 100:.0f} %.")
    reasons.append(f"Zmena znečistenia scény: {dirty * 100:+.0f} %.")

    return FusionResult(score=round(score, 4), verdict=verdict, no_evidence=False,
                        suspected_tampering=suspected, uncorroborated=uncorroborated,
                        worsened=worsened, conf_factor=round(conf_factor, 3), reasons=reasons)
