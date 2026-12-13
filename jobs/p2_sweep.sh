#!/bin/bash
# P2: skutočné prehľadávanie hyperparametrov ako SLURM job array.
#
# Prečo poľom, a nie dávkou sbatch: na PERUN je limit 4 uzly naraz,
# piata úloha sa odmietne. `--array=...%4` drží presne 4 v behu.
#
# Prečo je optimizer zadaný EXPLICITNE: pri `optimizer=auto` Ultralytics ticho ignoruje lr0
# ("'optimizer=auto' found, ignoring 'lr0=0.005'") a prehľadávanie rýchlosti učenia
# sa mení na 16 rovnakých behov.
#
# Prečo 2 sidy na bod: validačná sada má 49 prvkov, mAP50(M) skáče
# 0.30-0.47 medzi epochami a best.pt sa vyberá podľa tejto zašumenej metriky.
# Bez spriemerovania je časť rozdielu medzi konfiguráciami šum výberu checkpointu.
#
#   sbatch ~/dp/jobs/p2_sweep.sh
#   sbatch ~/dp/jobs/p2_sweep.sh tiles_v1_neg 60      # iný dataset / menej epoch

#SBATCH --job-name=p2_sweep
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-15%4

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
mkdir -p "$HOME/dp/jobs/logs"

DATASET="${1:-tiles_v1_neg}"
EPOCHS="${2:-80}"
I=$SLURM_ARRAY_TASK_ID

# Mriežka: 8 konfigurácií x 2 sidy. Prehľadávame to, čo reálne ovplyvňuje a doteraz
# sa ani raz neoverovalo: optimalizátor, rýchlosť učenia, silu augmentácií.
CONFIGS=(
  "AdamW 0.002 0.3 0.6"   # 0: ako teraz, ale s explicitným optimalizátorom — referenčný bod
  "AdamW 0.001 0.3 0.6"   # 1: pomalšie
  "AdamW 0.004 0.3 0.6"   # 2: rýchlejšie
  "AdamW 0.002 0.0 0.6"   # 3: bez copy-paste
  "AdamW 0.002 0.5 0.6"   # 4: silnejší copy-paste (drobné objekty)
  "AdamW 0.002 0.3 0.3"   # 5: slabšia mierková augmentácia
  "SGD   0.01  0.3 0.6"   # 6: SGD, bežný pre detektory lr
  "SGD   0.02  0.3 0.6"   # 7: SGD rýchlejšie
)
CFG_I=$(( I / 2 ))
SEED=$(( I % 2 ))
read -r OPT LR CP SC <<< "${CONFIGS[$CFG_I]}"

NAME="p2_c${CFG_I}_s${SEED}"
DATA="$PROJECT_DIR/datasets/$DATASET/data.yaml"

echo "==========================================================="
echo " array task $I -> konfigurácia $CFG_I, sid $SEED"
echo " optimizer=$OPT lr0=$LR copy_paste=$CP scale=$SC epochs=$EPOCHS"
echo " beh: $NAME"
echo "==========================================================="

python "$HOME/dp/projekt/tools/run_yolo_custom_train_v2.py" \
    --data "$DATA" \
    --weights "$PROJECT_DIR/weights/yolo26m_seg_taco_best.pt" \
    --project "$PROJECT_DIR/results/runs" --name "$NAME" \
    --epochs "$EPOCHS" --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer "$OPT" --lr0 "$LR" --seed "$SEED" \
    --copy-paste "$CP" --scale "$SC"

BEST="$PROJECT_DIR/results/runs/$NAME/weights/best.pt"
if [ -f "$BEST" ]; then
    cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
    echo "hotovo: weights/${NAME}_best.pt"
    # Najlepší mAP50(M) je hrubá orientácia; skutočný výber ide podľa eval_cv a hybridu.
    awk -F, 'NR>1 {if ($14+0>m) {m=$14+0; e=$1}} END {printf "najlepší mAP50(M)=%.4f na epoche %s\n", m, e}' \
        "$PROJECT_DIR/results/runs/$NAME/results.csv"
fi
