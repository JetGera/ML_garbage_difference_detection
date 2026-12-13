#!/bin/bash
# P18: koľko cropov EfficientNet naozaj ovplyvňuje verdikt.
#
# Teraz sa sieť prepúšťa až 15-krát v 4 mierkach na KAŽDÚ snímku — až 30 prechodov
# na pár, druhá najväčšia nákladová položka po detektore. Otázka z plánu P0
# («spočítať, koľko cropov ovplyvňuje verdikt») sa doteraz nemerala.
#
# Dôvod na pochybnosť je konkrétny: vyladenie váh fúzie pre sedem rôznych detektorov
# dvakrát dalo váhe signálu `dirty` nulu, teda verdikt sa bez neho zaobišiel.
# Ak aj zredukovaná sada cropov dáva rovnakú vyváženú presnosť, je to priama
# úspora času na notebooku, kde pipeline trvá 7.9 s.
#
# Len %1: hybrid_check zapisuje cache signálov do spoločného súboru a paralelné
# úlohy by sa navzájom prepísali.
#   sbatch --array=0-3%1 ~/dp/jobs/p18_effnet_crops.sh

#SBATCH --job-name=p18_crops
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
W="${1:-p4_mix_s0_best.pt}"

# Mriežka ide od štandardného nastavenia nadol: najprv menej cropov pri rovnakých mierkach,
# potom menej mierok. Tak je vidieť, čo presne prispieva — počet alebo rozmanitosť.
case $I in
  0) COUNT=15; SCALES="0.22,0.34,0.48,0.64"; TAG=c15_s4 ;;   # štandardne, kontrola
  1) COUNT=6;  SCALES="0.22,0.34,0.48,0.64"; TAG=c6_s4  ;;
  2) COUNT=15; SCALES="0.34,0.64";           TAG=c15_s2 ;;
  3) COUNT=4;  SCALES="0.48";                TAG=c4_s1  ;;   # minimum
  *) echo "žiadna taká úloha"; exit 0 ;;
esac

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
export EFFNET_CROP_MAX_COUNT="$COUNT"
export EFFNET_CROP_SCALES="$SCALES"

echo "==========================================================="
echo " Cropov: $COUNT   Mierky: $SCALES   Tag: $TAG"
echo "==========================================================="

# Kontrolujeme, že prepísania došli: ticho prevzaté predvolené hodnoty
# by zredukovali celé prehľadávanie na štyri rovnaké behy.
python - <<'PY'
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "launcher")
from method_scripts.efficientnet_cls import EFFICIENTNET_CLS_CONFIG as C
n, sc = C["score_crop_max_count"], tuple(C["score_crop_scales"])
print("konfigurácia vidí: cropov=%s mierky=%s" % (n, sc))
assert n == int(os.environ["EFFNET_CROP_MAX_COUNT"]), "cropy sa neprevzali"
want = tuple(float(v) for v in os.environ["EFFNET_CROP_SCALES"].split(","))
assert sc == want, "mierky sa neprevzali"
print("prepísania uplatnené")
PY

echo
echo "--- rýchlosť hybridu ---"
python -u tools/benchmark_pipeline.py \
    --pairs-root "$PROJECT_DIR/datasets/Dataset/!masks_for_training" \
    --limit 8 --device cuda --method hybrid --no-artifacts 2>&1 \
    | grep -E "^detektor|^verdikt|SPOLU medián|CIEĽ:"

echo
echo "--- kvalita verdiktu ---"
# Prepísania cropov idú do podprocesu cez prostredie.
#
# Plný výstup ukladáme do súboru a až POTOM filtrujeme. Prvý beh 21.09.2026
# posielal stderr priamo do grep, a keď hybrid_check spadol hneď na prvom riadku
# (nedeklarovaná SLURM_JOB_ID), chybová správa sa odfiltrovala — sekcia
# «kvalita verdiktu» vyšla jednoducho prázdna, bez jediného príznaku zlyhania.
RAW="$HOME/dp/jobs/logs/p18_hybrid_${TAG}.log"
if bash "$HOME/dp/jobs/hybrid_check.sh" "$W" "crops_$TAG" > "$RAW" 2>&1; then
    grep -E "full hybrid|Best weights|Current shipped|cleaned n=|extrakcia trvala" "$RAW" \
        || { echo "hybrid_check dobehol, ale hľadané riadky chýbajú — koniec logu:"; tail -15 "$RAW"; }
else
    CODE=$?
    echo "CHYBA: hybrid_check skončil s kódom $CODE — koniec logu:"
    tail -20 "$RAW"
fi
