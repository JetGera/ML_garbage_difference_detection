#!/bin/bash
# P37: EfficientNet dotrénovaný na výrezoch s označením z masiek, po foldoch scén.
#
# Klasifikátor sa učil na 82 celých fotografiách, hodnotenie však berie max cez výrezy
# a tam triedy neoddeľuje (experiments.md, 01.11.2026). Úlohy 0–4: model bez scén foldu k,
# 5: model zo všetkých scén (pre aplikáciu a „hotové“ cache), 6: dnešné váhy tým istým
# skórovaním (kontrola). Každá úloha potom spočíta pravdepodobnosti výrezov pre všetky
# snímky cache; agregácia a fúzia sa prepočítajú lokálne.
#
#   sbatch --array=0-6 ~/dp/jobs/p37_effnet_crops.sh        # sid 0
#   sbatch --array=0-5%4 ~/dp/jobs/p37_effnet_crops.sh 1   # druhý sid (výstupy s príponou _s1)
#SBATCH --job-name=p37_effc
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export HF_HUB_OFFLINE=1
DATA="$PROJECT_DIR/datasets/effnet_crops_20261101"
OUT="$PROJECT_DIR/results/p37"
mkdir -p "$OUT"
I=$SLURM_ARRAY_TASK_ID
SEED="${1:-0}"
SUF=""; [ "$SEED" != 0 ] && SUF="_s$SEED"
echo "=== P37 úloha $I, sid $SEED | $(hostname) ==="
if [ "$I" -le 4 ]; then K=$I; TAG="fold$I"; elif [ "$I" -eq 5 ]; then K=-1; TAG="all"; else TAG="baseline"; fi
if [ "$TAG" = baseline ]; then
  W="$PROJECT_DIR/weights/efficientnet_best.pt"
else
  W="$PROJECT_DIR/weights/p37_effnet_crops_${TAG}_s${SEED}.pt"
  python tools/effnet_crop_train.py --data "$DATA" --fold "$K" --seed "$SEED" --out "$W"
fi
python tools/effnet_crop_score.py --weights "$W" --images "$DATA/images.json" --out "$OUT/crops_${TAG}${SUF}.json"
