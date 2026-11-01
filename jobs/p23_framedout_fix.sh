#!/bin/bash
# P23: prepočet podvrhov „odpad mimo záberu" po oprave generátora (26.09.2026).
#
# Pôvodný `_make_framed_out` naťahoval pás 45 % výšky na celý záber (skreslenie 2.2×).
# Také skreslenie skutočný podvodník nevyrobí a mohlo uľahčiť bránam záberu a miesta
# prácu, ktorú majú robiť pri normálnej fotke. Opravený generátor berie okno s pomerom
# strán záberu a zväčšuje rovnomerne.
#
# Prepočítavajú sa len tie podvrhy: cache z P22 sa skopíruje bez nich a inkrementálna
# extrakcia doplní iba chýbajúce záznamy. Ostatné podvrhy sa pri extrakcii vygenerujú
# znova, deterministicky rovnaké.
#
#   sbatch --array=0-9%3 ~/dp/jobs/p23_framedout_fix.sh

#SBATCH --job-name=p23_fo
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

RUNS=(
    "p4_mix_s0_best.pt    p4mix0"
    "p4_mix_s1_best.pt    p4mix1"
    "p16_full_s0_best.pt  p16full0"
    "p16_full_s1_best.pt  p16full1"
    "p16_full_s2_best.pt  p16full2"
    "p16_full_s3_best.pt  p16full3"
    "p13_mixv2_s0_best.pt p13mixv2_0"
    "p13_mixv2_s1_best.pt p13mixv2_1"
    "p13_mixv2_s2_best.pt p13mixv2_2"
    "p13_mixv2_s3_best.pt p13mixv2_3"
)
read -r WEIGHTS_NAME TAG <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"

export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
export YOLO26_SEG_WEIGHTS="$PROJECT_DIR/weights/$WEIGHTS_NAME"
export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
SRC="$PROJECT_DIR/results/signals_cache/signals_${TAG}_f26.json"
export HYBRID_SIGNALS_CACHE="$PROJECT_DIR/results/signals_cache/signals_${TAG}_fo2.json"

echo "=== úloha ${SLURM_ARRAY_TASK_ID} | $WEIGHTS_NAME | $SRC -> $HYBRID_SIGNALS_CACHE | $(hostname) ==="
[ -f "$SRC" ] || { echo "CHYBA: chýba $SRC"; exit 1; }

python - "$SRC" <<'PY'
import json, os, sys
records = json.load(open(sys.argv[1], encoding="utf-8"))
kept = [r for r in records if r.get("kind") != "framed_out"]
json.dump(kept, open(os.environ["HYBRID_SIGNALS_CACHE"], "w", encoding="utf-8"))
print(f"skopírované {len(kept)} z {len(records)} záznamov (bez framed_out)")
PY

cd "$HOME/dp/projekt"
# Úlohy poľa štartujú naraz a každá pri štarte znova zapíše podvrhy; zápis je atomický
# (_atomic_imwrite), ale posun štartu ušetrí zbytočné súbežné zápisy.
sleep $(( (SLURM_ARRAY_TASK_ID % 3) * 20 ))
python -u tools/eval_hybrid.py extract 2>&1 | grep -vE ": cached$"
python - <<'PY'
import json, os
records = json.load(open(os.environ["HYBRID_SIGNALS_CACHE"], encoding="utf-8"))
ok = [r for r in records if r.get("signals") and not r.get("error")]
fo = [r for r in ok if r["kind"] == "framed_out"]
print(f"záznamov: {len(ok)} v poriadku, framed_out: {len(fo)}")
PY
