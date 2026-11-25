#!/bin/bash
# P38 príprava: pLitterStreet (Zenodo 8288500, CC BY 4.0) → YOLO-seg s maskami zo SAM 2.
#
# pLitterStreet má len obdĺžniky; maska každého objektu vzniká zo SAM 2 s obdĺžnikom ako
# výzvou (tools/convert_plitter.py). Overenie na našich 53 dvojiciach (08.11.2026): SAM
# z obdĺžnikov ručných masiek dal IoU 0.796 proti ručnej maske, samotný obdĺžnik 0.529.
# Podmnožina 3500 snímok drží podiel externých dát porovnateľný s BePLi (3332 snímok).
#
#   sbatch ~/dp/jobs/p38_prep_plitter.sh

#SBATCH --job-name=p38_prep
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

D="$PROJECT_DIR/datasets/external/plitter"
OUT="$PROJECT_DIR/datasets/external/plitter_yolo"
cd "$D"
[ -d images ] || unzip -q images.zip -d images
[ -d ann ] || unzip -q annotations.zip -d ann
cd "$HOME/dp/projekt"
rm -rf "$OUT"
python -u tools/convert_plitter.py \
    --ann "$D/ann/annotations/10_class_splits/annotations_all.json" \
    --images "$D/images" --out "$OUT" --max-images 3500 --seed 0 \
    --sam "$PROJECT_DIR/weights/sam2.1_b.pt" --device 0
ls "$OUT/images/train" | wc -l
