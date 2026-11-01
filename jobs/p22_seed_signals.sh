#!/bin/bash
# P22: signály hybridu pre VŠETKY sidy kandidátov na zmrazenie, jedným kódom.
#
# Prečo: výber modelu podľa verdiktu doteraz stál na jednom sidu každej konfigurácie
# (p16_full_s0, p13_mixv2_s1, ...). Pri IoU sme sa už dvakrát presvedčili, že jeden beh
# nehovorí nič — poradie sa pri dvoch sidoch otočilo oproti štyrom. A od 26.09.2026 sú
# v nasadení vypnuté filtre „obrovských" masiek a veľkých blobov, takže staré cache (r2)
# sú s novými číslami neporovnateľné. Tu sa preto všetko meria znova, tým istým kódom
# a s výslovne uvedeným nastavením filtrov.
#
# Súbežne bežia dve úlohy (%2): polovica limitu 4 uzlov ostáva pre iné práce.
#
#   sbatch --array=0-9%2 ~/dp/jobs/p22_seed_signals.sh

#SBATCH --job-name=p22_seeds
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

RUNS=(
    "p4_mix_s0_best.pt    p4mix0_f26"
    "p4_mix_s1_best.pt    p4mix1_f26"
    "p16_full_s0_best.pt  p16full0_f26"
    "p16_full_s1_best.pt  p16full1_f26"
    "p16_full_s2_best.pt  p16full2_f26"
    "p16_full_s3_best.pt  p16full3_f26"
    "p13_mixv2_s0_best.pt p13mixv2_0_f26"
    "p13_mixv2_s1_best.pt p13mixv2_1_f26"
    "p13_mixv2_s2_best.pt p13mixv2_2_f26"
    "p13_mixv2_s3_best.pt p13mixv2_3_f26"
)
read -r WEIGHTS_NAME TAG <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"

# Nastavenie filtrov nasadené od 26.09.2026 — uvedené výslovne, aby log sám hovoril,
# čím sa meralo, aj keby sa predvolená hodnota v config.py neskôr zmenila.
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$WEIGHTS_NAME"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
export HYBRID_SIGNALS_CACHE="$PROJECT_DIR/results/signals_cache/signals_$TAG.json"
mkdir -p "$(dirname "$HYBRID_SIGNALS_CACHE")"

echo "=== úloha ${SLURM_ARRAY_TASK_ID} | $WEIGHTS_NAME -> $TAG | $(hostname) ==="
echo "filtre: HUGE=$YOLO26_HUGE_FILTER LARGE_BLOB=$YOLO26_LARGE_BLOB_FILTERS"
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "CHYBA: chýba $YOLO26_SEG_WEIGHTS"; exit 1; }
[ -f "$EFFICIENTNET_CLS_WEIGHTS" ] || { echo "CHYBA: chýbajú váhy EfficientNet"; exit 1; }

cd "$HOME/dp/projekt"
START=$(date +%s)
python -u tools/eval_hybrid.py extract
echo "extrakcia trvala $(( ($(date +%s) - START) / 60 )) min"
python -u tools/ablation.py "$HYBRID_SIGNALS_CACHE" 2>&1 | head -8

python - <<'PY'
import json, os
from pathlib import Path
records = json.loads(Path(os.environ["HYBRID_SIGNALS_CACHE"]).read_text(encoding="utf-8"))
ok = [r for r in records if r.get("signals") and not r.get("error")]
bad = [r["id"] for r in records if r.get("error")]
print(f"záznamov: {len(ok)} v poriadku, {len(bad)} s chybou {bad[:5]}")
PY
