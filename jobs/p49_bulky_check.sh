#!/bin/bash
# P49: druhá vetva pre objemný odpad — záťaž „čisto → čisto“ a replikácia so SAM 3 (tools/p49_bulky_check.py).
#   sbatch --array=0-1 ~/dp/jobs/p49_bulky_check.sh     # 0 GroundingDINO, 1 SAM 3
#SBATCH --job-name=p49_bulky
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
export HF_HUB_OFFLINE=1
cd "$HOME/dp/projekt"
R="$PROJECT_DIR/results/p49"; mkdir -p "$R"
S="$PROJECT_DIR/results/p46/signals_p16full0.json"
PY="$HOME/venvs/gdino/bin/python"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  [ -f "$R/boxes_gdino.json" ] || cp "$PROJECT_DIR/results/p46/boxes.json" "$R/boxes_gdino.json"
  "$PY" -u tools/p49_bulky_check.py detect --backend gdino --signals "$S" --out "$R/boxes_gdino.json"
else
  "$PY" -u tools/p49_bulky_check.py detect --backend sam3 --signals "$S" --out "$R/boxes_sam3.json" \
      --sam3 "$PROJECT_DIR/weights/sam3.pt"
fi
