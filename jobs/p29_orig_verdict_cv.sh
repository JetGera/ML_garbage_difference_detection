#!/bin/bash
# P29: krížová validácia VERDIKTU pre recept PÔVODNÉHO modelu — modely foldov z P26.
#
# P25 dal verdikt receptu nasadeného modelu na nových miestach 0.776. Proti pôvodnému modelu
# (0.763) sa tým prírastok nepreukázal (11 : 9, p = 0.82) — lenže 0.763 je hotový pôvodný model
# na scénach, z ktorých časť videl. Pôvodný si scény takmer nepamätá (IoU 0.392 hotový proti
# 0.386 v CV, P26), ale pri verdikte to overené nie je. Tu sa verdikt jeho receptu počíta
# presne ako v P25: každý model foldu z P26 spočíta signály len pre páry svojho foldu, páry
# mimo foldov sa rozdelia podľa md5 skupiny. Filtre pôvodného modelu (staré), ako v zmrazenej
# tabuľke; výplň z `signals_orig_oldfilt.json` sa v analýze nepoužíva.
#
#   sbatch --array=0-4%1 ~/dp/jobs/p29_orig_verdict_cv.sh

#SBATCH --job-name=p29_ovcv
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

K=$SLURM_ARRAY_TASK_ID
export YOLO26_HUGE_FILTER=1          # vlastné (staré) filtre pôvodného modelu
export YOLO26_LARGE_BLOB_FILTERS=1
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/p26_origcv_fold${K}_s0_best.pt"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
export HYBRID_SIGNALS_CACHE="$PROJECT_DIR/results/signals_cache/signals_p29ocv_fold${K}.json"
BASE="$PROJECT_DIR/results/signals_cache/signals_orig_oldfilt.json"
export FOLDS="$HOME/dp/projekt/results/cv/folds.json"
export K

echo "=== fold $K | $YOLO26_SEG_WEIGHTS | $(hostname) ==="
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "CHYBA: chýbajú váhy foldu"; exit 1; }

python - "$BASE" <<'PY'
import hashlib, json, os, re, sys
records = json.load(open(sys.argv[1], encoding="utf-8"))
folds = json.load(open(os.environ["FOLDS"], encoding="utf-8"))["folds"]
k = int(os.environ["K"])
fold_of = {g: f["fold"] for f in folds for g in f["groups"]}

def group(rec):
    parts = rec["before"].replace("\\", "/").split("/")
    parent, folder = parts[-3], parts[-2]
    m = re.match(r"^(\d+)", folder)
    if parent in ("!masks_for_training", "Dataset") and m:
        return m.group(1)
    return f"{parent}/{folder}"

def assigned(rec):
    g = group(rec)
    if g in fold_of:
        return fold_of[g]
    return int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % len(folds)

keep = []
mine = 0
for rec in records:
    if assigned(rec) == k:
        mine += 1
        continue
    rec = dict(rec)
    rec["copied_from"] = "signals_orig_oldfilt (výplň, NEPOUŽÍVAŤ)"
    keep.append(rec)
json.dump(keep, open(os.environ["HYBRID_SIGNALS_CACHE"], "w", encoding="utf-8"))
print(f"páry foldu na výpočet: {mine}, výplň: {len(keep)}")
PY

python -u tools/eval_hybrid.py extract 2>&1 | grep -vE ": cached$"
python - <<'PY'
import json, os
records = json.load(open(os.environ["HYBRID_SIGNALS_CACHE"], encoding="utf-8"))
fresh = [r for r in records if "copied_from" not in r]
ok = [r for r in fresh if r.get("signals") and not r.get("error")]
print(f"záznamov foldu: {len(ok)} v poriadku z {len(fresh)}")
PY
