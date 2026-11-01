"""Nájde páry, ktorých „po“ nie je nová fotografia, ale úprava snímky „pred“.

Prečo to existuje
-----------------
Pri rozbore konformnej kontroly (24.09.2026) sa ukázalo, že jeden z troch podvrhov,
ktoré určujú celý výsledok (`not_cleaned_real_68`), nie je znovu odfotené miesto: jeho
„po“ je snímka „pred“, z ktorej generatívny model vymazal odpad. Rovnakým spôsobom však
vznikli aj niektoré „po“ **v kladnej triede** — v scéne 66 model odstránil odpad aj
pracovníkov v reflexných vestách a pár je označený ako skutočné upratovanie. Ten istý
druh obrázka má teda v dátach obe značky, a pre protipodvodovú vrstvu je to podvrh vždy.

Názov súboru nestačí (`Dataset/65/after.png` a `66/after.png` nemajú „AI“ v mene), takže
sa odvodenie meria:

  identical  „po“ je pixel po pixeli tá istá snímka ako „pred“
  derived    fázová korelácia nenájde žiadny posun (< 1 px) a horná štvrtina záberu,
             kam odpad zvyčajne nesiaha, sa zhoduje (korelácia > 0.9). Nová fotka
             z ruky sa vždy posunie aspoň o pár pixelov.
  named_ai   meno súboru hovorí „AI“ (`AI_after.png`, `after_AI.png`), hoci geometria
             odvodenie nepotvrdí — generátor v scénach 1 a 3 prekreslil celý záber
             aj s posunutým výrezom, takže posun nie je nulový
  photo      všetko ostatné

`generated` = derived alebo named_ai: „po“ vyrobil generatívny model zo snímky „pred“.

Syntetické podvrhy (`paintover`, `stillgarbage`, ...) sú odvodené z definície a
nemerajú sa. Výstup číta `tools/conformal_review.py`.

    python tools/find_derived_afters.py results/signals_r2/signals_p16full0_r2.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
DATASET = _PROJEKT.parent / "Dataset"
OUT = _PROJEKT / "results" / "conformal" / "derived_afters.json"
# Druhy, ktoré majú byť skutočné fotografie. Ostatné negatívy sú syntetické z definície.
PHOTO_KINDS = {"cleaned", "already_clean", "not_cleaned_real", "not_same_scene", "still_garbage"}
MAX_SHIFT_PX = 1.0      # na 512 px dlhšej strane
MIN_TOP_CORR = 0.9
_AI_NAME = re.compile(r"(^|[_\-\s])ai([_\-\s.]|$)", re.IGNORECASE)


def local_path(cluster_path: str) -> Path | None:
    marker = "/dp/Dataset/"
    if marker not in cluster_path:
        return None
    return DATASET / cluster_path.split(marker, 1)[1]


def measure(before: Path, after: Path) -> dict:
    ib = cv2.imread(str(before), cv2.IMREAD_GRAYSCALE)
    ia = cv2.imread(str(after), cv2.IMREAD_GRAYSCALE)
    if ib is None or ia is None:
        return {"class": "unreadable"}
    if ib.shape == ia.shape and np.array_equal(ib, ia):
        return {"class": "identical", "shift_px": 0.0, "top_corr": 1.0}
    ia = cv2.resize(ia, (ib.shape[1], ib.shape[0]))
    scale = 512 / max(ib.shape)
    fb = cv2.resize(ib, None, fx=scale, fy=scale).astype(np.float32)
    fa = cv2.resize(ia, None, fx=scale, fy=scale).astype(np.float32)
    window = cv2.createHanningWindow(fb.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(fb, fa, window)
    top = slice(0, fb.shape[0] // 4)
    top_corr = float(np.corrcoef(fb[top].ravel(), fa[top].ravel())[0, 1])
    shift = float(np.hypot(dx, dy))
    derived = shift < MAX_SHIFT_PX and top_corr > MIN_TOP_CORR
    return {"class": "derived" if derived else "photo", "shift_px": round(shift, 3),
            "top_corr": round(top_corr, 4), "response": round(float(response), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path, help="ľubovoľný signals_*.json (páry sú vo všetkých rovnaké)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    result = {}
    for record in json.loads(args.cache.read_text(encoding="utf-8")):
        if record.get("kind") not in PHOTO_KINDS:
            continue
        before, after = local_path(record["before"]), local_path(record["after"])
        if after is None:
            continue    # „po“ mimo Dataset/ = syntetický podvrh z eval_hybrid/fakes
        if not (before and before.exists() and after.exists()):
            result[record["id"]] = {"class": "missing", "kind": record["kind"]}
            continue
        info = measure(before, after)
        info.update({"kind": record["kind"], "after": after.name,
                     "ai_in_name": bool(_AI_NAME.search(after.stem))})
        if info["class"] == "photo" and info["ai_in_name"]:
            info["class"] = "named_ai"
        info["generated"] = info["class"] in ("derived", "named_ai")
        result[record["id"]] = info

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    flagged = {k: v for k, v in result.items() if v["class"] in ("identical", "derived", "named_ai")}
    print(f"zmeraných párov: {len(result)}, odvodených alebo zhodných: {len(flagged)}\n")
    print(f"{'pár':<24} {'druh':<18} {'trieda':<10} {'posun':>7} {'korel.':>7}  súbor")
    print("-" * 84)
    for key, info in sorted(flagged.items(), key=lambda kv: (kv[1]["kind"], kv[0])):
        print(f"{key:<24} {info['kind']:<18} {info['class']:<10} {info.get('shift_px', 0):>7.2f} "
              f"{info.get('top_corr', 0):>7.3f}  {info.get('after', '')}"
              + ("  (AI v mene)" if info.get("ai_in_name") else ""))
    missing = [k for k, v in result.items() if v["class"] == "missing"]
    if missing:
        print(f"\nlokálne chýba: {len(missing)} ({', '.join(missing[:6])}{'…' if len(missing) > 6 else ''})")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
