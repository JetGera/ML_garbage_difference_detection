"""Výrezy na dotrénovanie EfficientNet: označenie z ručných masiek (01.11.2026).

Klasifikátor sa učil na celých fotografiách, v hodnotení však posudzuje aj výrezy a na nich
triedy neoddeľuje (experiments.md, 01.11.2026). Tu sa z 55 anotovaných dvojíc vyrobia výrezy
na tej istej mriežke ako pri inferencii (4 mierky × 9 polôh + celá snímka):

  „pred“, celá snímka            → znečistené
  „pred“, výrez s maskou ≥ 0,2 % plochy a ≥ 200 px → znečistené
  „pred“, výrez bez jediného pixelu masky          → čisté (tá istá scéna, len bez odpadu)
  „po“ poctivého upratania, celá snímka aj výrezy  → čisté
  ostatné výrezy „pred“ sa vynechajú (nejasné).

„Po“ vygenerované alebo zhodné s „pred“ (derived_afters.json) sa nepoužije. Každý výrez nesie
skupinu scény, aby sa dalo trénovať po foldoch `results/cv/folds.json` bez úniku do testu.

    python tools/effnet_crop_data.py --out <priečinok>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))

from metrics.extract_method_metrics import discover_pairs  # noqa: E402
from hybrid_population import excluded_ids, load_derived  # noqa: E402

SCALES = (0.22, 0.34, 0.48, 0.64)
MIN_SIDE = 60
SIZE = 384
DIRTY_FRAC, DIRTY_PX = 0.002, 200


def grid_crops(h: int, w: int):
    """(x0, y0, strana) — tá istá mriežka ako EfficientNetClsRunner._build_scoring_crops, bez limitu 15."""
    out, seen = [], set()
    for scale in SCALES:
        side = min(max(MIN_SIDE, int(round(min(h, w) * scale))), min(h, w))
        mx, my = max(0, w - side), max(0, h - side)
        for x0, y0 in [(0, my), (mx // 2, my), (mx, my), (0, my // 2), (mx // 2, my // 2), (mx, my // 2),
                       (0, 0), (mx // 2, 0), (mx, 0)]:
            if (x0, y0, side) not in seen:
                seen.add((x0, y0, side))
                out.append((x0, y0, side))
    return out


def group_of(before_path: str) -> str:
    """Skupina scény ako v jobs/p36_orig_verdict_oldpp.sh: číslo priečinka pod !masks_for_training."""
    parts = before_path.replace("\\", "/").split("/")
    m = re.match(r"^(\d+)", parts[-2])
    return m.group(1) if parts[-3] in ("!masks_for_training", "Dataset") and m else f"{parts[-3]}/{parts[-2]}"


def _after_key(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    return f"{parts[-2]}/{parts[-1]}".lower()


def read(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"nečitateľné: {path}")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for label in ("dirty", "clean"):
        (args.out / label).mkdir(parents=True, exist_ok=True)

    derived = load_derived()
    identical, generated = excluded_ids(derived)
    # derived_afters.json nesie len meno súboru; cestu „po“ dá cache signálov s tými istými id.
    cache = json.loads((_PROJEKT / "results/freeze/verdict/signals_p16full0.json").read_text(encoding="utf-8"))
    bad_afters = {_after_key(r["after"]) for r in cache if r["id"] in identical | generated}
    pairs, _ = discover_pairs()
    manifest, stats = {}, {"dirty": 0, "clean": 0, "skipped": 0, "afters_excluded": 0}

    def save(img, label, name, meta):
        crop = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(args.out / label / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        manifest[f"{label}/{name}"] = {"label": label, **meta}
        stats[label] += 1

    for pair in pairs:
        pid, group = pair["pair_id"], group_of(pair["before_path"])
        before = read(pair["before_path"])
        mask = cv2.imread(pair["ground_truth_mask_path"], cv2.IMREAD_GRAYSCALE)
        if mask.shape[:2] != before.shape[:2]:
            mask = cv2.resize(mask, (before.shape[1], before.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = mask > 0
        tag = re.sub(r"[^0-9A-Za-z]+", "_", pid)
        meta = {"group": group, "pair_id": pid}
        save(before, "dirty", f"{tag}__b__full.jpg", {**meta, "side": "before", "crop": "full"})
        for i, (x0, y0, s) in enumerate(grid_crops(*before.shape[:2])):
            px = int(mask[y0:y0 + s, x0:x0 + s].sum())
            if px >= max(DIRTY_PX, DIRTY_FRAC * s * s):
                label = "dirty"
            elif px == 0:
                label = "clean"
            else:
                stats["skipped"] += 1
                continue
            save(before[y0:y0 + s, x0:x0 + s], label, f"{tag}__b__{i:02d}.jpg",
                 {**meta, "side": "before", "crop": i, "mask_frac": round(px / (s * s), 5)})

        after_path = Path(pair["after_path"])
        if _after_key(str(after_path)) in bad_afters or after_path.stem.lower().startswith("ai_"):
            stats["afters_excluded"] += 1
            continue
        after = read(str(after_path))
        save(after, "clean", f"{tag}__a__full.jpg", {**meta, "side": "after", "crop": "full"})
        for i, (x0, y0, s) in enumerate(grid_crops(*after.shape[:2])):
            save(after[y0:y0 + s, x0:x0 + s], "clean", f"{tag}__a__{i:02d}.jpg", {**meta, "side": "after", "crop": i})

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=0), encoding="utf-8")
    print(f"dvojíc {len(pairs)}, skupín {len({m['group'] for m in manifest.values()})}, {stats}")


if __name__ == "__main__":
    main()
