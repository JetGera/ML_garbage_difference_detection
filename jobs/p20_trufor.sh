#!/bin/bash
# P20: TruFor na všetkých „po“ a „pred“ zo sady párov verdiktu.
#
# Otázka: rozozná forenzný detektor „po“, z ktorého generatívny model vymazal odpad?
# Šesť takých párov v dátach nevyrobil nikto z nás (AI/experiments.md, 24.09.2026),
# takže je to test na útoku iného pôvodu, než na aký je detektor naladený.
#
# Beží v samostatnom venv `forensics` nad projekt-base (vidí jeho torch/CUDA, sám
# pridáva transformers a yacs) — zamknuté prostredie detektora sa nemení.
#
#   sbatch ~/dp/jobs/p20_trufor.sh

#SBATCH --job-name=p20_trufor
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

TRUFOR_DIR="$PROJECT_DIR/third_party/TruFor/TruFor_train_test"
PAIRS="$HOME/dp/projekt/results/forensics/pairs.json"
OUT="$PROJECT_DIR/results/forensics/trufor.json"

echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) ==="
[ -f "$TRUFOR_DIR/pretrained_models/weights/trufor.pth.tar" ] || { echo "CHYBA: chýbajú váhy TruFor"; exit 1; }
[ -f "$PAIRS" ] || { echo "CHYBA: chýba $PAIRS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$HOME/dp/projekt"
python -u tools/trufor_eval.py --pairs "$PAIRS" --trufor-dir "$TRUFOR_DIR" --out "$OUT"
