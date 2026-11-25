#!/bin/bash
# P50: ansámbel sidov p16_full v CV po scénach. Do ansámblu idú všetky behy p27_cv_fold{K}_p16full_s*,
# ktorých najlepšia epocha > 15 (pravidlo zrútenia z P27) — rozhodnuté automaticky, nie podľa výsledku.
#   sbatch --dependency=afterany:<ids> ~/dp/jobs/p50_seed_ensemble.sh
#SBATCH --job-name=p50_ens
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0
RUNS="$PROJECT_DIR/results/runs"
SPECS=()
for K in 0 1 2 3 4; do
  S=""
  for d in "$RUNS"/p27_cv_fold${K}_p16full_s*; do
    [ -f "$d/results.csv" ] && [ -f "$PROJECT_DIR/weights/$(basename $d)_best.pt" ] || continue
    e=$(awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {print e+0}' "$d/results.csv")
    s=${d##*_s}
    if [ "$e" -gt 15 ]; then S="${S:+$S,}$s"; else echo "fold $K sid $s vynechaný (najlepšia epocha $e)"; fi
  done
  SPECS+=("$K=$S")
done
echo "ansámble: ${SPECS[*]}"
python -u tools/p50_seed_ensemble_cv.py --out "$PROJECT_DIR/results/p50" --seeds "${SPECS[@]}" \
    --cache-dir "$PROJECT_DIR/results/p42_area/cache" --weights-dir "$PROJECT_DIR/weights" \
    --dataset-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training"
