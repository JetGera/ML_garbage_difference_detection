#!/bin/bash
# P1, krok 1: rezanie dlaždicového datasetu podľa mierky inferencie.
# CPU úloha — GPU tu netreba, a procesorových hodín máme 44 237.
#
#   sbatch ~/dp/jobs/p1_tiles.sh
#
# Vytvára dve sady:
#   tiles_v1      — 273 dlaždíc (všetky so smetím + 15% prázdnych)      -> základný beh
#   tiles_v1_neg  — 573 dlaždíc (to isté + 300 negatívov z "po") -> overenie hypotézy o falošných plochách

#SBATCH --job-name=p1_tiles
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=cpu_short
#SBATCH --account=perun26011508
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
BUILDER="$HOME/dp/projekt/tools/build_custom_yolo_dataset.py"

echo "Node: $(hostname) | CPUs: $SLURM_CPUS_PER_TASK"
echo "Zdroj: $SRC"
ls "$SRC" | wc -l | xargs echo "priečinkov v zdroji:"
echo

echo "############ 1/2 základná sada (bez negatívov) ############"
python "$BUILDER" --tiles \
    --src-root "$SRC" \
    --out-root "$PROJECT_DIR/datasets/tiles_v1" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives 0

echo
echo "############ 2/2 sada s negatívmi z 'po' ############"
python "$BUILDER" --tiles \
    --src-root "$SRC" \
    --out-root "$PROJECT_DIR/datasets/tiles_v1_neg" \
    --train 0.8 --val 0.2 \
    --empty-ratio 0.15 \
    --after-negatives 300

echo
echo "=== SÚHRN ==="
for d in tiles_v1 tiles_v1_neg; do
    p="$PROJECT_DIR/datasets/$d"
    echo "$d:"
    for s in train val; do
        n=$(ls "$p/images/$s" 2>/dev/null | wc -l)
        echo "   $s: $n obrázkov"
    done
    du -sh "$p" | awk '{print "   veľkosť: "$1}'
    echo "   data.yaml:"; sed 's/^/     /' "$p/data.yaml"
done
