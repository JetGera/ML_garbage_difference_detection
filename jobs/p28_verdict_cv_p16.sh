#!/bin/bash
# P28: krížová validácia VERDIKTU pre recept p16_full modelmi foldov z P27 (analógia P25).
#
# P24 ukázal, že IoU nasadeného modelu (0.677) je nadhodnotené tréningovými scénami — na
# nových miestach 0.48. Verdikt stojí na tom istom detektore, takže aj jeho 0.85 je podozrivé.
# Tu každý model foldu spočíta signály hybridu len pre páry svojho foldu (scény, ktoré pri
# učení nevidel); páry mimo všetkých foldov (skutočné negatíva, scény 53–66 bez masky —
# nevidel ich žiadny detektor) sa rozdelia medzi foldy podľa md5 skupiny.
#
# Aby sa nepočítalo 5 × 186 párov: cache sa predvyplní ostatnými záznamami z nasadeného
# `signals_p4mix0_fo2.json` s poľom `copied_from` a extrakcia doplní len páry foldu.
# V analýze sa berú výlučne páry foldu; skopírované záznamy sú len výplň.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p28_verdict_cv_p16.sh

#SBATCH --job-name=p28_vcv16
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
# Foldy 0 a 1 sa v P27 so sidom 0 zrútili (NaN v strate od epochy 12 a 3, pravidlo <= 15),
# opakované so sidom 1 (pole 92848); fold 1 sa zrútil aj so sidom 1 (NaN od epochy 11) → sid 2.
SEED=0; case "$K" in 0) SEED=1 ;; 1) SEED=2 ;; esac
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/p27_cv_fold${K}_p16full_s${SEED}_best.pt"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
export HYBRID_SIGNALS_CACHE="$PROJECT_DIR/results/signals_cache/signals_p28cv16_fold${K}.json"
BASE="$PROJECT_DIR/results/signals_cache/signals_p4mix0_fo2.json"   # len výplň, páry foldu sa počítajú nanovo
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
    rec["copied_from"] = "signals_p4mix0_fo2 (výplň, NEPOUŽÍVAŤ)"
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
