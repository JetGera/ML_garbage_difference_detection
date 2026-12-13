#!/bin/bash
# P1, krok 3: vyhodnotenie natrénovaných váh na všetkých pároch cez 5-fold CV.
# Cieľ — prekonať IoU 0.334 (súčasný yolo26_seg po filtri plochých blobov).
#
#   sbatch ~/dp/jobs/p1_eval.sh p1_tiles_base_best.pt p1_base          # plný beh
#   sbatch ~/dp/jobs/p1_eval.sh p1_tiles_base_best.pt smoke        3    # kontrola na 3 pároch
#
# Váhy sa do konfigurácie metódy dosadzujú cez premennú prostredia, aby sa
# neupravoval config.py na klastri: runner číta weights_path z konfigurácie, a my ho prekrývame.

#SBATCH --job-name=p1_eval
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# eval_cv trvá ~43 s na pár pri yolo26_seg; 51 párov x 5 foldov -> rátame s 3 h

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

WEIGHTS_NAME="${1:-p1_tiles_base_best.pt}"
TAG="${2:-p1_base}"
MAX_PAIRS="${3:-}"   # prázdne = všetky páry; číslo = rýchla kontrola
WEIGHTS_PATH="$PROJECT_DIR/weights/$WEIGHTS_NAME"
DATASET_ROOT="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
OUT="$PROJECT_DIR/results/eval_$TAG"

echo "==========================================================="
echo " Job:      $SLURM_JOB_ID na $(hostname)"
echo " Váhy:     $WEIGHTS_PATH"
echo " Dáta:     $DATASET_ROOT"
echo " Výsledok: $OUT"
echo "==========================================================="
[ -f "$WEIGHTS_PATH" ] || { echo "CHYBA: chýbajú váhy $WEIGHTS_PATH"; exit 1; }

# Pipeline berie váhy z yolo26_seg/config.py. Prekrývame za behu kópiou konfigurácie.
export YOLO26_SEG_WEIGHTS="$WEIGHTS_PATH"
mkdir -p "$OUT"

START=$(date +%s)
python "$HOME/dp/projekt/tools/eval_cv.py" \
    --methods yolo26_seg \
    --folds 5 \
    --device cuda \
    --dataset-root "$DATASET_ROOT" \
    --out-root "$OUT"
END=$(date +%s)

echo
echo "=== HOTOVO za $(( (END-START)/60 )) min ==="
find "$OUT" -name "*.json" -newermt "-1 hour" | head -5
echo
echo "--- súhrn (IoU treba porovnať so základným 0.334) ---"
OUT="$OUT" python - <<'PY'
import json, os, glob
out = os.environ.get("OUT", "")
files = sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True))
for f in files[-3:]:
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print("neprečítané", f, e); continue
    print("\n==", os.path.basename(f))
    def walk(o, depth=0):
        if depth > 3: return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (int, float)) and any(s in k.lower() for s in ("iou", "recall", "precision", "f1", "acc")):
                    print("   %-28s %s" % (k, round(v, 4) if isinstance(v, float) else v))
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o[:5]:
                walk(v, depth + 1)
    walk(d)
PY
