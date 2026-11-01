#!/bin/bash
# P21: Qwen2.5-VL-7B ako zero-shot sudca páru — jeden pevný prompt, jeden beh.
#
# Prompt a mapovanie odpovede na verdikt sú zapísané v tools/vlm_judge.py PRED behom
# a po ňom sa nemenia (inak by to bolo ladenie na teste). Strop z plánu: jeden deň,
# jeden riadok v tabuľke, publikuje sa, čo vyšlo.
#
#   sbatch ~/dp/jobs/p21_vlm.sh

#SBATCH --job-name=p21_vlm
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
source "$PROJECT_DIR/envs/forensics/bin/activate"

MODEL="$PROJECT_DIR/models/Qwen2.5-VL-7B-Instruct"
PAIRS="$HOME/dp/projekt/results/forensics/pairs.json"
OUT="$PROJECT_DIR/results/forensics/vlm_qwen25vl7b.json"

echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) ==="
[ -f "$MODEL/config.json" ] || { echo "CHYBA: chýba model $MODEL"; exit 1; }
[ -f "$PAIRS" ] || { echo "CHYBA: chýba $PAIRS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$HOME/dp/projekt"
python -u tools/vlm_judge.py --pairs "$PAIRS" --model "$MODEL" --out "$OUT"
