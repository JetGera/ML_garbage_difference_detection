#!/bin/bash
# P40: pseudo-značky z modelov s otvoreným slovníkom (GroundingDINO-tiny + SAM-base), tools/exp_pseudo_labels.py.
#   PART A  kvalita pseudo-masiek na 55 anotovaných snímkach „pred“ (IoU / presnosť / úplnosť, 6 vopred
#           daných nastavení, results/exp_pseudo/prereg.json)
#   PART B  objemný odpad: pravidlo záchrany pri bráne dôkazov na populácii verdiktu (64 + 59) + záťaž P49
#   PART C  pseudo-značky neanotovaných snímok (Dataset/53–66, bonus, !tests) najlepším nastavením z A
#           -> dlaždice YOLO-seg datasets/custom/pseudo_tiles_yolo (+ verdict_folds.tsv pre p40b)
# Potom tréning: jobs/p40b_pseudo_train.sh (závisí od tohto jobu).
#
# Modely (schválené na stiahnutie): IDEA-Research/grounding-dino-tiny (~0.7 GB), facebook/sam-vit-base
# (~0.4 GB) do HF_HOME z env.sh. Výpočtové uzly nemusia mať internet (P46/P49 bežali s HF_HUB_OFFLINE=1),
# preto najprv raz na login uzle:
#   bash ~/dp/jobs/p40_pseudo.sh download
# Potom:
#   sbatch ~/dp/jobs/p40_pseudo.sh
#   sbatch --dependency=afterok:<jobid> --array=0-4%2 ~/dp/jobs/p40b_pseudo_train.sh
# (sacct na PERUN nefunguje — stav cez squeue -u $USER). Ak sbatch hlási chybu kvôli CRLF:
#   sed -i 's/\r$//' ~/dp/jobs/p40_pseudo.sh ~/dp/jobs/p40b_pseudo_train.sh

#SBATCH --job-name=p40_pseudo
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
cd "$HOME/dp/projekt"

# Prostredie: venv z P46/P49 (transformers + projekt), inak projekt-base.
if [ -x "$HOME/venvs/gdino/bin/python" ]; then
    PY="$HOME/venvs/gdino/bin/python"
else
    conda activate projekt-base
    PY="$(command -v python)"
fi

if [ "${1:-}" = "download" ]; then
    "$PY" - <<'PY'
from huggingface_hub import snapshot_download
for rid in ("IDEA-Research/grounding-dino-tiny", "facebook/sam-vit-base"):
    print(rid, "->", snapshot_download(rid))
PY
    exit 0
fi
export HF_HUB_OFFLINE=1
export PYTHONIOENCODING=utf-8

R="$PROJECT_DIR/results/exp_pseudo"
CACHE="$R/cache"
PAIRS="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
DATASET="$HOME/dp/Dataset"                      # tam ukazujú cesty v signáloch (P46 ich čítal)
SIGNALS="$HOME/dp/projekt/results/freeze/verdict/signals_p16full0.json"
[ -f "$SIGNALS" ] || SIGNALS="$PROJECT_DIR/results/p46/signals_p16full0.json"
STRESS="$PROJECT_DIR/results/p49/stress_pairs.json"
mkdir -p "$R"
echo "=== P40 pseudo A/B/C | $(hostname) | $PY ==="

# Kontrola vstupov: radšej spadnúť hneď než po hodine.
missing=0
for f in "$PAIRS" "$DATASET/bonus" "$DATASET/!tests" "$DATASET/57/before.jpg" "$SIGNALS" "$STRESS" \
         "$HOME/dp/projekt/results/conformal/derived_afters.json" "$HOME/dp/projekt/results/cv/folds.json" \
         "$HOME/dp/projekt/results/eval_hybrid/fakes"; do
    [ -e "$f" ] || { echo "CHYBA: chýba $f"; missing=1; }
done
"$PY" -c "import transformers, torchvision, scipy, cv2, yaml; print('transformers', transformers.__version__)" || missing=1
"$PY" - <<'PY' || missing=1
from transformers import AutoProcessor, SamProcessor
AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny"); SamProcessor.from_pretrained("facebook/sam-vit-base")
print("modely v cache: ok")
PY
[ "$missing" = 0 ] || { echo "CHYBA: chýbajú vstupy (pozri vyššie); modely: bash ~/dp/jobs/p40_pseudo.sh download"; exit 1; }

COMMON=(--out "$R" --cache "$CACHE" --dataset "$DATASET" --signals "$SIGNALS" --stress "$STRESS")
"$PY" -u tools/exp_pseudo_labels.py part_a "${COMMON[@]}" --pairs-root "$PAIRS"
"$PY" -u tools/exp_pseudo_labels.py part_b "${COMMON[@]}"
"$PY" -u tools/exp_pseudo_labels.py part_c "${COMMON[@]}" \
    --pseudo-src "$PROJECT_DIR/datasets/custom/pseudo_src" \
    --pseudo-tiles "$PROJECT_DIR/datasets/custom/pseudo_tiles_yolo"

T="$PROJECT_DIR/datasets/custom/pseudo_tiles_yolo"
echo "pseudo dlaždice: $(ls "$T/images/train" | wc -l), so značkou: $(find "$T/labels/train" -name '*.txt' -size +0 | wc -l)"
[ -s "$T/verdict_folds.tsv" ] || { echo "CHYBA: chýba $T/verdict_folds.tsv"; exit 1; }
echo "hotovo: $R/part_a.json part_b.json part_c.json viz/"
