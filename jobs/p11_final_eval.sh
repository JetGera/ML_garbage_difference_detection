#!/bin/bash
# P11: prepočet kľúčových kandidátov na OPRAVENOM kóde.
#
# Prečo je prepočet potrebný. 17.09.2026 sa ukázalo, že na klastri zaostávali tri súbory:
#   metrics/extract_method_metrics.py  — vyhľadávanie párov videlo 52 scén namiesto 55
#                                        (v priečinkoch 43, 44, 45 po dva označené páry)
#   yolo26_seg/postprocess.py          — rozpočet zásobníka masiek 400 MB namiesto 2 GB,
#                                        preto sa na hustých scénach masky počítali
#                                        v zníženom rozlíšení
#   tools/build_custom_yolo_dataset.py — rovnaká strata troch párov pri rezaní dlaždíc
#
# Relatívne závery predchádzajúcich behov to nenarúša: chyba bola spoločná pre všetky,
# a poradie sa nemenilo. Ale absolútne čísla v práci musia byť
# vypočítané na úplných dátach a v plnom rozlíšení, preto sa kľúčoví kandidáti
# prepočítavajú tu. Tagy so sufixom v55, aby predchádzajúce výsledky zostali.
#
#   sbatch --array=0-4%2 ~/dp/jobs/p11_final_eval.sh

#SBATCH --job-name=p11_eval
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
mkdir -p "$HOME/dp/jobs/logs"
cd "$HOME/dp/projekt"

I="${SLURM_ARRAY_TASK_ID:-0}"
D="$PROJECT_DIR/datasets/Dataset/!masks_for_training"

# Kandidáti: traja z Paretovho frontu plus dvaja referenční, voči ktorým
# sa v práci počíta prírastok (prvý dlaždicový a pôvodný model).
CANDIDATES=(
  p4_ours_only_s1_best.pt
  p4_mix_s0_best.pt
  p2_c6_s1_best.pt
  p1_tiles_neg_best.pt
  yolo26m_seg_custom_best.pt
)
W="${CANDIDATES[$I]}"
TAG="$(basename "$W" _best.pt)_v55"
OUT="$PROJECT_DIR/results/eval_$TAG"

export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$W"
[ -f "$YOLO26_SEG_WEIGHTS" ] || { echo "CHYBA: chýba $YOLO26_SEG_WEIGHTS"; exit 1; }

echo "==========================================================="
echo " Job:   ${SLURM_JOB_ID} na $(hostname)"
echo " Váhy:  $YOLO26_SEG_WEIGHTS"
echo " Tag:   $TAG"
echo "==========================================================="

# Poistka proti zopakovaniu samotnej chyby, kvôli ktorej sa prepočet robí.
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "metrics"); sys.path.insert(0, "launcher")
from extract_method_metrics import discover_pairs
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor as P
pairs, _ = discover_pairs(Path("/mnt/project/perun26011508/datasets/Dataset/!masks_for_training"))
budget_mb = P.MASK_STACK_BUDGET_BYTES // 1_000_000
print("párov nájdených: %d | rozpočet masiek: %d MB" % (len(pairs), budget_mb))
assert len(pairs) == 55, "očakávalo sa 55 párov, kód na klastri zaostal"
assert budget_mb >= 2000, "rozpočet masiek je malý — masky sa budú počítať v zníženom rozlíšení"
print("kontrola prešla")
PY

START=$(date +%s)
python -u tools/eval_cv.py \
    --methods yolo26_seg --folds 5 --device auto \
    --dataset-root "$D" --out-root "$OUT"
END=$(date +%s)
echo
echo "=== HOTOVO ($TAG) za $(( (END-START)/60 )) min ==="
