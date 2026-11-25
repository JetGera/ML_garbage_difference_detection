"""Páry, skupiny scén a rozdelenie dev/test pre P40.

Fold páru sa určuje PRESNE tak ako v P28 (`jobs/p28_verdict_cv_p16.sh`): skupina = číslo
priečinka scény pod `!masks_for_training`/`Dataset`, inak „rodič/priečinok“; skupiny
z `results/cv/folds.json` majú svoj fold, ostatné md5(skupina) % 5. Vďaka tomu signály
hybridu z `signals_p28cv16_all.json` pre každý pár pochádzajú z modelu foldu, ktorý jeho
scénu pri učení nevidel — a dev fold agenta je ten istý fold.

Dev = fold 3 (ladí sa na ňom prompt, nástroje, počet krokov). Test = ostatné foldy.
Fold 3 sa vybral PRED akýmkoľvek behom agenta, len podľa zloženia: 18 párov (11 kladných,
7 záporných) pokrýva 6 zo 7 druhov negatív (chýba len already_clean), kým fold 0 má pri
tej istej veľkosti iba 4 negatíva a žiadnu výplň.
Rozdelenie je po scénach, nie po pároch: syntetické podvrhy sú vyrobené z „pred“ tej
istej scény, takže by inak únik bol istý.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[2]
AI_ROOT = PROJEKT.parent
PAIRS = PROJEKT / "results" / "forensics" / "pairs.json"
FOLDS = PROJEKT / "results" / "cv" / "folds.json"
CV_SIGNALS = PROJEKT / "results" / "signals_cv" / "signals_p28cv16_all.json"
CLUSTER_PREFIX = "/mnt/home/mastke283/dp/"
DEV_FOLD = 3
# Váhy foldov z P27 (sidy podľa p28_verdict_cv_p16.sh: fold 0 → s1, fold 1 → s2, inak s0).
FOLD_SEED = {0: 1, 1: 2}


def fold_weights(fold: int) -> Path:
    seed = FOLD_SEED.get(fold, 0)
    return PROJEKT / "weights" / "cluster_all" / f"p27_cv_fold{fold}_p16full_s{seed}_best.pt"


def local_path(path: str) -> Path:
    """Cesta z klastra (pairs.json) → lokálna; projekt aj Dataset ležia pod AI/."""
    p = path.replace("\\", "/")
    if p.startswith(CLUSTER_PREFIX):
        return AI_ROOT / p[len(CLUSTER_PREFIX):]
    return Path(p)


def scene_group(before: str) -> str:
    parts = before.replace("\\", "/").split("/")
    parent, folder = parts[-3], parts[-2]
    m = re.match(r"^(\d+)", folder)
    if parent in ("!masks_for_training", "Dataset") and m:
        return m.group(1)
    return f"{parent}/{folder}"


def load_folds() -> dict[str, int]:
    folds = json.loads(FOLDS.read_text(encoding="utf-8"))["folds"]
    return {g: f["fold"] for f in folds for g in f["groups"]}, len(folds)


def assign_fold(before: str, fold_of: dict[str, int], n_folds: int) -> int:
    g = scene_group(before)
    if g in fold_of:
        return fold_of[g]
    return int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % n_folds


def load_pairs(populations=("photo", "generated")) -> list[dict]:
    """Páry z pairs.json s poľami `fold`, `split` (dev/test) a lokálnymi cestami."""
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    fold_of, n_folds = load_folds()
    out = []
    for pair in pairs:
        if pair.get("population") not in populations:
            continue
        pair = dict(pair)
        pair["fold"] = assign_fold(pair["before"], fold_of, n_folds)
        pair["split"] = "dev" if pair["fold"] == DEV_FOLD else "test"
        pair["before_local"] = str(local_path(pair["before"]))
        pair["after_local"] = str(local_path(pair["after"]))
        out.append(pair)
    return out


def load_cv_signals() -> dict[str, dict]:
    records = json.loads(CV_SIGNALS.read_text(encoding="utf-8"))
    return {r["id"]: r for r in records if r.get("signals") and "copied_from" not in r}
