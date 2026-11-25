#!/bin/bash
# P48: VERDIKT p16 so zjednotením veľkých inštancií (>= 0.5 % snímky) s maskou SAM 3 z promptu boxu
# (P45: IoU +0.0065, 22/3). Ten istý kód a výplň ako P44, porovnanie so signals_p44_p16_fold*:
#   python tools/compare_verdict_cv.py --dir results/signals_cv/p44 #       --prefixes signals_p44_p16_fold signals_p48_p16sam3_fold --names p16 p16+sam3
#
#   sbatch --array=0-4 ~/dp/jobs/p48_sam3_verdict.sh

#SBATCH --job-name=p48_vsam3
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

W="$PROJECT_DIR/weights"
C="$PROJECT_DIR/results/signals_cache"
B="$C/signals_p4mix0_fo2.json"
# tag | váhy | filtre | fold | výplň — modely foldov p16 ako P44, navyše zjednotenie veľkých inštancií so SAM 3
JOBS=(
  "p48_p16sam3_fold0|$W/p27_cv_fold0_p16full_s1_best.pt|new|0|$B"
  "p48_p16sam3_fold1|$W/p27_cv_fold1_p16full_s2_best.pt|new|1|$B"
  "p48_p16sam3_fold2|$W/p27_cv_fold2_p16full_s0_best.pt|new|2|$B"
  "p48_p16sam3_fold3|$W/p27_cv_fold3_p16full_s0_best.pt|new|3|$B"
  "p48_p16sam3_fold4|$W/p27_cv_fold4_p16full_s0_best.pt|new|4|$B"
)
export YOLO26_SAM_UNION="$W/sam3.pt" YOLO26_SAM_UNION_MIN_FRAC=0.005
IFS="|" read -r TAG WEIGHTS FILTERS K BASE <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
if [ "$FILTERS" = old ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1
else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
export YOLO26_SEG_WEIGHTS="$WEIGHTS"
export EFFICIENTNET_CLS_WEIGHTS="$W/efficientnet_best.pt"
export HYBRID_SIGNALS_CACHE="$C/signals_$TAG.json"
export FOLDS="$HOME/dp/projekt/results/cv/folds.json"
export K
echo "=== $TAG | $WEIGHTS | filtre $FILTERS | fold $K | $(hostname) ==="
grep -q 'getpid' launcher/method_scripts/yolo26_seg/runner.py || { echo "CHYBA: runner bez opravy priečinkov"; exit 1; }
rm -f "$HYBRID_SIGNALS_CACHE"

if [ "$K" != "-1" ]; then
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

keep, mine = [], 0
for rec in records:
    if assigned(rec) == k:
        mine += 1
        continue
    rec = dict(rec)
    rec["copied_from"] = "výplň (NEPOUŽÍVAŤ)"
    keep.append(rec)
json.dump(keep, open(os.environ["HYBRID_SIGNALS_CACHE"], "w", encoding="utf-8"))
print(f"páry foldu na výpočet: {mine}, výplň: {len(keep)}")
PY
fi

python -u tools/eval_hybrid.py extract 2>&1 | grep -vE ": cached$"
python - <<'PY'
import json, os
records = json.load(open(os.environ["HYBRID_SIGNALS_CACHE"], encoding="utf-8"))
fresh = [r for r in records if "copied_from" not in r]
ok = [r for r in fresh if r.get("signals") and not r.get("error")]
print(f"záznamov: {len(ok)} v poriadku z {len(fresh)}")
PY
