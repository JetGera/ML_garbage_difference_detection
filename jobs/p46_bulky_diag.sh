#!/bin/bash
# P46: GroundingDINO (bez dotrénovania) na objemný odpad, snímky pred/po populácie verdiktu.
#   sbatch ~/dp/jobs/p46_bulky_diag.sh
#SBATCH --job-name=p46_bulky
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
export HF_HUB_OFFLINE=1
cd "$HOME/dp/projekt"
"$HOME/venvs/gdino/bin/python" -u tools/p46_bulky_diag.py \
    --signals "$PROJECT_DIR/results/p46/signals_p16full0.json" --out "$PROJECT_DIR/results/p46/boxes.json"
