#!/bin/bash
# P8: meranie rýchlosti všetkých kandidátov jedným behom — tabuľka pre kapitolu o optimalizácii.
#
# Meria sa CELÝ pipeline na ťažkých scénach (strana >= 1600, zapína sa dlaždicovanie),
# v dvoch režimoch: ako teraz a bez zápisu artefaktov (zápis stojí ~1.3 s na pár
# a treba ho len eval_cv, aplikácii — nie).
#
# Cieľová platforma pre «<= 3 s» — klaster (H200), nie notebook: na notebooku pipeline
# treba demonštračne, tam je prioritou kvalita.
#
#   sbatch ~/dp/jobs/p8_bench_all.sh
#   sbatch ~/dp/jobs/p8_bench_all.sh 6      # menej párov, rýchlejšie

#SBATCH --job-name=p8_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

N="${1:-8}"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"

# Kandidáti: pôvodný, včerajší víťaz, víťaz prehľadávania, stabilný variant.
CANDIDATES="p4_mix_s0_best.pt p16_full_s0_best.pt"

echo "###########################################################"
echo "#  MERANIE RÝCHLOSTI VŠETKÝCH KANDIDÁTOV, H200, $N ťažkých párov"
echo "###########################################################"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

for W in $CANDIDATES; do
    P="$PROJECT_DIR/weights/$W"
    if [ ! -f "$P" ]; then
        echo "--- $W: súbor chýba, preskakujem"
        continue
    fi
    export YOLO26_SEG_WEIGHTS="$P"
    for METHOD in yolo26_seg hybrid; do
        for MODE in "" "--no-artifacts"; do
            LABEL="$W | $METHOD | $([ -z "$MODE" ] && echo "so zápisom" || echo "bez zápisu")"
            echo "=========================================================="
            echo "  $LABEL"
            echo "=========================================================="
            python -u tools/benchmark_pipeline.py \
                --pairs-root "$D" --limit "$N" --device cuda \
                --method "$METHOD" $MODE 2>&1 \
                | grep -E "^relevantnosť|^zhoda scén|^detektor|^verdikt|SPOLU medián|minimum|maximum|CIEĽ:" \
                | sed "s|^|    |"
            echo
        done
    done
done

echo "###########################################################"
echo "#  Súhrn zostaviť z riadkov «SPOLU medián» vyššie"
echo "###########################################################"
