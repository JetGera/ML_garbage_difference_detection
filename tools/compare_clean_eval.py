"""P31: porovnanie čistého prepočtu IoU s pôvodnými výsledkami, pár po páre.

Každý rozdiel mimo párov 43 / 43#2 (oprava masky) znamená, že stará hodnota bola
kontaminovaná maskou iného modelu (súbežné behy, rovnaký priečinok artefaktov).

    python tools/compare_clean_eval.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
NEW = _PROJEKT / "results" / "p31"
CV = _PROJEKT / "results" / "cv_eval"
FREEZE = _PROJEKT / "results" / "freeze" / "masks"
MASK_FIX = {"43", "43#2"}

# tag P31 → pôvodný zdroj (súbor alebo priečinok s metrics.json)
OLD = {
    "p4mix0_new": FREEZE / "p4_mix_s0_fz.json",
    "p16full0_new": FREEZE / "p16_full_s0_fz.json",
    "orig_old": FREEZE / "yolo26m_seg_custom_oldfilters.json",
    "orig_new": CV / "eval_p26_orig_new",
    **{f"p24f{k}_new": CV / f"eval_p24_cv_fold{k}_mix_s{1 if k == 3 else 0}" for k in range(5)},
    **{f"p26f{k}_{m}": CV / f"eval_p26_origcv_fold{k}_s0_{m}" for k in range(5) for m in ("old", "new")},
    **{f"p27f{k}_new": CV / f"eval_p27_cv_fold{k}_p16full_s{ {0: 1, 1: 2}.get(k, 0)}" for k in range(5)},
}


def load(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    if path.is_dir():
        files = sorted(glob.glob(str(path / "2026*" / "metrics.json")))
        if not files:
            return None
        path = Path(files[-1])
    data = json.loads(path.read_text(encoding="utf-8"))
    return {e["pair_id"]: e["pixel_metrics"]["iou"] for e in data["methods"][0]["entries"] if e.get("pixel_metrics")}


def main() -> None:
    report = {}
    for tag, old_path in OLD.items():
        new = load(NEW / f"eval_p31_{tag}")
        old = load(old_path)
        if new is None or old is None:
            print(f"{tag:14s} chýba ({'nový' if new is None else 'starý'})")
            continue
        changed = {p: (old.get(p), new.get(p)) for p in sorted(set(old) | set(new))
                   if abs((old.get(p) or 0.0) - (new.get(p) or 0.0)) > 1e-4}
        other = {p: v for p, v in changed.items() if p not in MASK_FIX}
        report[tag] = {"old_mean": sum(old.values()) / len(old), "new_mean": sum(new.values()) / len(new),
                       "mask_fix": {p: v for p, v in changed.items() if p in MASK_FIX}, "contaminated": other}
        print(f"{tag:14s} {report[tag]['old_mean']:.4f} -> {report[tag]['new_mean']:.4f}  "
              f"43: {', '.join(f'{p} {a:.3f}->{b:.3f}' for p, (a, b) in report[tag]['mask_fix'].items()) or '—'}"
              f"  | iné: {', '.join(f'{p} {a:.3f}->{b:.3f}' for p, (a, b) in other.items()) or 'žiadne'}")
    (NEW / "comparison.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
