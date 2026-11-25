#!/bin/bash
# P60: predvolený detektor (a model bez BePLi) na cudzej ulici — ohorky z lojony/cigarette-litter-street-photos
# (Valencia, 125 fotografií 4000×1800, CC BY 4.0). Úplnosť po veľkosti, type záberu a svetle.
#   tools/eval_external_butts.py; dáta: $PROJECT_DIR/datasets/external/lojony_cig_street/frames
#   sbatch ~/dp/jobs/p60_ext_butts.sh
#SBATCH --job-name=p60_ext_butts
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
export PYTHONIOENCODING=utf-8
DATA="$PROJECT_DIR/datasets/external/lojony_cig_street/frames"
R="$PROJECT_DIR/results/exp_external_butts"
[ -f "$DATA/train/metadata.jsonl" ] || { echo "CHYBA: chýba $DATA"; exit 1; }
python -u tools/eval_external_butts.py --data "$DATA" --out "$R/p16" --weights "$PROJECT_DIR/weights/p16_full_s0_best.pt"
[ -f "$PROJECT_DIR/weights/p4_mix_s0_best.pt" ] && python -u tools/eval_external_butts.py --data "$DATA" --out "$R/p4mix" \
    --weights "$PROJECT_DIR/weights/p4_mix_s0_best.pt"
echo "hotovo: $R"
