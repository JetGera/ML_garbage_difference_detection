#!/bin/bash
# P32: čistý prepočet signálov hybridu pre všetky čísla verdiktu v práci (25.10.2026).
#
# Brána záberu číta masku detektora zo súboru `before_masks` v priečinku
# `results/yolo26_seg/<sekunda>__<pár>`. Pri súbežných úlohách na tých istých pároch
# (P22: desať modelov naraz; P28 a P29 počítali páry toho istého foldu v tom istom čase)
# si úlohy mohli súbor prepísať — rovnaká chyba, ktorá v P30 pokazila IoU. Runner už
# pridáva mikrosekundy a PID; tu sa znova počítajú tri hotové modely (cache od nuly)
# a krížové validácie P25 / P28 / P29 (len páry foldu, výplň sa neráta).
#
#   sbatch --array=0-17%4 ~/dp/jobs/p32_verdict_clean.sh

#SBATCH --job-name=p32_vcl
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
cd "$HOME/dp/projekt"

W="$PROJECT_DIR/weights"
C="$PROJECT_DIR/results/signals_cache"
# tag | váhy | filtre | fold (-1 = všetky páry) | výplň pre fold
JOBS=(
  "p32_p4mix0|$W/p4_mix_s0_best.pt|new|-1|"
  "p32_p16full0|$W/p16_full_s0_best.pt|new|-1|"
  "p32_orig|$W/yolo26m_seg_custom_best.pt|old|-1|"
  "p32_p25cv_fold0|$W/p24_cv_fold0_mix_s0_best.pt|new|0|$C/signals_p4mix0_fo2.json"
  "p32_p25cv_fold1|$W/p24_cv_fold1_mix_s0_best.pt|new|1|$C/signals_p4mix0_fo2.json"
  "p32_p25cv_fold2|$W/p24_cv_fold2_mix_s0_best.pt|new|2|$C/signals_p4mix0_fo2.json"
  "p32_p25cv_fold3|$W/p24_cv_fold3_mix_s1_best.pt|new|3|$C/signals_p4mix0_fo2.json"
  "p32_p25cv_fold4|$W/p24_cv_fold4_mix_s0_best.pt|new|4|$C/signals_p4mix0_fo2.json"
  "p32_p28cv16_fold0|$W/p27_cv_fold0_p16full_s1_best.pt|new|0|$C/signals_p4mix0_fo2.json"
  "p32_p28cv16_fold1|$W/p27_cv_fold1_p16full_s2_best.pt|new|1|$C/signals_p4mix0_fo2.json"
  "p32_p28cv16_fold2|$W/p27_cv_fold2_p16full_s0_best.pt|new|2|$C/signals_p4mix0_fo2.json"
  "p32_p28cv16_fold3|$W/p27_cv_fold3_p16full_s0_best.pt|new|3|$C/signals_p4mix0_fo2.json"
  "p32_p28cv16_fold4|$W/p27_cv_fold4_p16full_s0_best.pt|new|4|$C/signals_p4mix0_fo2.json"
  "p32_p29ocv_fold0|$W/p26_origcv_fold0_s0_best.pt|old|0|$C/signals_orig_oldfilt.json"
  "p32_p29ocv_fold1|$W/p26_origcv_fold1_s0_best.pt|old|1|$C/signals_orig_oldfilt.json"
  "p32_p29ocv_fold2|$W/p26_origcv_fold2_s0_best.pt|old|2|$C/signals_orig_oldfilt.json"
  "p32_p29ocv_fold3|$W/p26_origcv_fold3_s0_best.pt|old|3|$C/signals_orig_oldfilt.json"
  "p32_p29ocv_fold4|$W/p26_origcv_fold4_s0_best.pt|old|4|$C/signals_orig_oldfilt.json"
)
IFS="|" read -r TAG WEIGHTS FILTERS K BASE <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
if [ "$FILTERS" = old ]; then export YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1
else export YOLO26_HUGE_FILTER=0 YOLO26_LARGE_BLOB_FILTERS=0; fi
export YOLO26_SEG_WEIGHTS="$WEIGHTS"
export EFFICIENTNET_CLS_WEIGHTS="$W/efficientnet_best.pt"
export HYBRID_SIGNALS_CACHE="$C/signals_$TAG.json"
export FOLDS="$HOME/dp/projekt/results/cv/folds.json"
export K
echo "=== $TAG | $WEIGHTS | filtre $FILTERS | fold $K | $(hostname) ==="
grep -q 'getpid' launcher/method_scripts/yolo26_seg/runner.py || { echo "CHYBA: runner bez opravy priečinkov"; exit 1; }
rm -f "$HYBRID_SIGNALS_CACHE"

if [ "$K" != "-1" ]; then
python - "$BASE" <<'PY'
import hashlib, json, os, re, sys
records = json.load(open(sys.argv[1], encoding="utf-8"))
folds = json.load(open(os.environ["FOLDS"], encoding="utf-8"))["folds"]
k = int(os.environ["K"])
fold_of = {g: f["fold"] for f in folds for g in f["groups"]}

def group(rec):
    parts = rec["before"].replace("\\", "/").split("/")
    parent, folder = parts[-3], parts[-2]
    m = re.match(r"^(\d+)", folder)
    if parent in ("!masks_for_training", "Dataset") and m:
        return m.group(1)
    return f"{parent}/{folder}"

def assigned(rec):
    g = group(rec)
    if g in fold_of:
        return fold_of[g]
    return int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % len(folds)

keep, mine = [], 0
for rec in records:
    if assigned(rec) == k:
        mine += 1
        continue
    rec = dict(rec)
    rec["copied_from"] = "výplň (NEPOUŽÍVAŤ)"
    keep.append(rec)
json.dump(keep, open(os.environ["HYBRID_SIGNALS_CACHE"], "w", encoding="utf-8"))
print(f"páry foldu na výpočet: {mine}, výplň: {len(keep)}")
PY
fi

python -u tools/eval_hybrid.py extract 2>&1 | grep -vE ": cached$"
python - <<'PY'
import json, os
records = json.load(open(os.environ["HYBRID_SIGNALS_CACHE"], encoding="utf-8"))
fresh = [r for r in records if "copied_from" not in r]
ok = [r for r in fresh if r.get("signals") and not r.get("error")]
print(f"záznamov: {len(ok)} v poriadku z {len(fresh)}")
PY
