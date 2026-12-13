#!/bin/bash
# P9: cena prekrytia dlaždíc — koľko IoU stojí zrýchlenie.
#
# Prekrytie 0.30 dáva 15 dlaždíc na 12-Mpx snímku a cena inferencie je lineárna v počte
# dlaždíc. Zníženie na 0.15 dáva ~12 dlaždíc, teda mínus 20 % času detektora
# bez jedinej novej závislosti. Cena v IoU sa doteraz nemerala — len
# predpokladala. Tu sa meria tým istým protokolom eval_cv na tých istých 52 pároch.
#
# Batch dlaždíc sa meria zároveň: na H200 je pamäte dosť, ale úzke miesto môže byť
# nie v nej, ale v réžii spúšťania jadra.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p9_tiling.sh
#   sbatch --array=0-4%2 ~/dp/jobs/p9_tiling.sh p4_mix_s0_best.pt

#SBATCH --job-name=p9_tile
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
W="${1:-p2_c6_s1_best.pt}"
DATASET_ROOT="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# Mriežka: tri prekrytia pri štandardnom batchi + dva batche pri štandardnom prekrytí.
# Rozdelené, a nie plný kríž: prekrytie mení KVALITU a rýchlosť,
# batch — len rýchlosť, ich vzájomné pôsobenie nie je zaujímavé.
case $I in
  0) OVERLAP=0.30; BATCH=4;  TAG=ov30_b4 ;;
  1) OVERLAP=0.20; BATCH=4;  TAG=ov20_b4 ;;
  2) OVERLAP=0.15; BATCH=4;  TAG=ov15_b4 ;;
  3) OVERLAP=0.30; BATCH=8;  TAG=ov30_b8 ;;
  4) OVERLAP=0.30; BATCH=12; TAG=ov30_b12 ;;
  *) echo "žiadna taká úloha"; exit 0 ;;
esac

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
export YOLO26_TILE_OVERLAP="$OVERLAP"
export YOLO26_TILE_BATCH="$BATCH"
OUT="$PROJECT_DIR/results/eval_tile_$TAG"

echo "==========================================================="
echo " Job:        ${SLURM_JOB_ID} na $(hostname)"
echo " Váhy:       $YOLO26_SEG_WEIGHTS"
echo " Prekrytie:  $OVERLAP     Batch dlaždíc: $BATCH"
echo "==========================================================="

# Kontrolujeme, že prepísanie došlo do konfigurácie: ticho prevzatá
# predvolená hodnota by zredukovala celé prehľadávanie na päť rovnakých behov.
python - <<'PY'
import sys, os
sys.path.insert(0, ".")
sys.path.insert(0, "launcher")
from method_scripts.yolo26_seg.config import YOLO26_SEG_CONFIG as C
ov, bs = C["tile_overlap_ratio"], C["tile_batch_size"]
print("konfigurácia vidí: prekrytie=%s batch=%s" % (ov, bs))
assert abs(ov - float(os.environ["YOLO26_TILE_OVERLAP"])) < 1e-9, "prekrytie sa neprevzalo"
assert bs == int(os.environ["YOLO26_TILE_BATCH"]), "batch sa neprevzal"
print("prepísania uplatnené")
PY

START=$(date +%s)
python -u tools/eval_cv.py \
    --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$DATASET_ROOT" --out-root "$OUT"
END=$(date +%s)

echo
echo "=== HOTOVO ($TAG) za $(( (END-START)/60 )) min ==="
echo
echo "--- čistá rýchlosť pipeline pri rovnakých nastaveniach ---"
python -u tools/benchmark_pipeline.py \
    --pairs-root "$DATASET_ROOT" --limit 8 --device cuda \
    --method yolo26_seg --no-artifacts 2>&1 \
    | grep -E "^detektor|SPOLU medián|CIEĽ:"
