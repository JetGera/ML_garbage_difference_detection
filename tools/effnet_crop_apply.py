"""Signály EfficientNet z modelov P37 (dotrénovaných na výrezoch) do kanonických cache kap. 8.

`dirty_signed` a `dirty_delta` sa prepočítajú z pravdepodobností výrezov
(`results/p37/crops_*.json`, `tools/effnet_crop_score.py`) tou istou agregáciou ako v
EfficientNetClsRunner (0,92·max + 0,08·priemer). Krížová validácia berie model foldu,
ktorý scénu dvojice nevidel (rovnaké priradenie ako jobs/p36_orig_verdict_oldpp.sh),
„hotové“ cache model zo všetkých scén. Pôvodné cache ostanú ako `*_pre_p37.json`.

    python tools/effnet_crop_apply.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
P37 = _PROJEKT / "results" / "p37"
F = _PROJEKT / "results" / "freeze" / "verdict"
C = _PROJEKT / "results" / "signals_cv"
SETS = {F / "signals_p16full0.json": False, F / "signals_p4mix0_fo2.json": False,
        F / "signals_orig_oldfilters.json": False, C / "signals_p28cv16_all.json": True,
        C / "signals_p25cv_all.json": True, C / "signals_p29ocv_all.json": True}
MAX_WEIGHT = 0.92  # EFFICIENTNET_CLS_CONFIG["score_crop_max_weight"]


def dirty_prob(crops: list[float]) -> float:
    return MAX_WEIGHT * max(crops) + (1 - MAX_WEIGHT) * sum(crops) / len(crops)


def main() -> None:
    folds = json.loads((_PROJEKT / "results" / "cv" / "folds.json").read_text(encoding="utf-8"))["folds"]
    fold_of = {g: f["fold"] for f in folds for g in f["groups"]}

    def assigned(rec: dict) -> int:
        parts = rec["before"].replace("\\", "/").split("/")
        m = re.match(r"^(\d+)", parts[-2])
        g = m.group(1) if parts[-3] in ("!masks_for_training", "Dataset") and m else f"{parts[-3]}/{parts[-2]}"
        return fold_of[g] if g in fold_of else int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % len(folds)

    crops = {t: json.loads((P37 / f"crops_{t}.json").read_text(encoding="utf-8"))
             for t in ("all", "fold0", "fold1", "fold2", "fold3", "fold4")}
    for path, is_cv in SETS.items():
        backup = path.with_name(path.stem + "_pre_p37.json")
        if backup.exists():
            raise SystemExit(f"už existuje {backup.name}: P37 je zrejme aplikovaný")
        records = json.loads(path.read_text(encoding="utf-8"))
        changed = 0
        for rec in records:
            s = rec.get("signals")
            if not s:
                continue
            model = f"fold{assigned(rec)}" if is_cv else "all"
            d = dirty_prob(crops[model][rec["before"]]) - dirty_prob(crops[model][rec["after"]])
            rec["effnet_p37"] = {"model": model, "old_dirty_signed": s["dirty_signed"]}
            s["dirty_signed"], s["dirty_delta"] = round(d, 6), round(max(0.0, min(1.0, d)), 6)
            changed += 1
        shutil.copy2(path, backup)
        path.write_text(json.dumps(records), encoding="utf-8")
        print(f"{path.name}: {changed} záznamov, záloha {backup.name}")


if __name__ == "__main__":
    main()
