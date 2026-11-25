#!/bin/bash
# P40b: recept p16_full + pseudo-značky (z jobs/p40_pseudo.sh, PART C) v tých istých 5 foldoch po scénach
# ako P27/P28 — základ porovnania je krížová validácia p28cv16 (modely foldov P27), nie nasadený model.
#
# Recept bez zmeny (ako p27_scene_cv_p16.sh): l, 60 epôch, 1280, SGD 0.01, naše dlaždice + DWSD + BePLi
# train, val len naše. Pridané je len: pseudo dlaždice do train.
#
# Únik: pseudo-snímky nie sú v žiadnej z 55 anotovaných scén (IoU foldov je čisté). Časť z nich je však
# v populácii verdiktu (clean_extra_53–64, negatívy z !tests); vo verdiktovej CV P28 hodnotí každú takú
# dvojicu model jedného foldu. Preto sa vo folde K vyradia pseudo-snímky, ktorých dvojica patrí foldu K
# (datasets/custom/pseudo_tiles_yolo/verdict_folds.tsv, rovnaké pravidlo skupín ako p28_verdict_cv_p16.sh).
#
# Sid: ako základ p28cv16 — fold 0 sid 1, fold 1 sid 2, ostatné sid 0 (P27 sa so sidom 0 zrútil).
# Zrútenie (trvalé NaN alebo najlepšia epocha <= 15, tools/audit_training_nan.py, pravidlo z 21.09.2026):
# job skončí kódom 3 bez vyhodnotenia a vypíše príkaz na opakovanie s iným sidom.
#
#   sbatch --dependency=afterok:<p40_jobid> --array=0-4%2 ~/dp/jobs/p40b_pseudo_train.sh   # tréning + IoU
#   sbatch --array=K ~/dp/jobs/p40b_pseudo_train.sh <SID>                # opakovanie zrúteného foldu
#   sbatch --array=0-4%2 ~/dp/jobs/p40b_pseudo_train.sh auto verdict     # signály verdiktu (ako P28), po tréningu
# %2 = najviac 2 uzly naraz (limit 4 uzly, gpu18/19 obsadené inými). Stav cez squeue (sacct nefunguje).
# CRLF z Windows: sed -i 's/\r$//' ~/dp/jobs/p40b_pseudo_train.sh
#
# Vyhodnotenie (lokálne po stiahnutí výsledkov):
#   python tools/audit_training_nan.py --runs <RUNS> --out results/exp_pseudo/p40b_nan_audit.json
#   python tools/eval_scene_cv.py --results <results> --run-pattern "eval_p40_pseudo_fold{k}_s{seed}" \
#       --fold-seed 0=1 --fold-seed 1=2 --reference eval_p33_p16full0_new --out results/cv/scene_cv_p40_pseudo.json
#   python tools/exp_pseudo_labels.py compare_cv --new results/cv/scene_cv_p40_pseudo.json   # vs P27 (0.611)
#   python tools/compare_verdict_cv.py --dir results/signals_cv \
#       --prefixes signals_p28cv16_fold signals_p40pseudo_fold --names p16_full p16_pseudo

#SBATCH --job-name=p40b_pseudo
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

K=$SLURM_ARRAY_TASK_ID
SEED="${1:-auto}"
MODE="${2:-train}"               # train | verdict
if [ "$SEED" = "auto" ]; then SEED=0; case "$K" in 0) SEED=1 ;; 1) SEED=2 ;; esac; fi
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
DWSD="$PROJECT_DIR/datasets/external/dwsd_yolo"
BEPLI="$PROJECT_DIR/datasets/external/bepli_yolo"
PSEUDO="$PROJECT_DIR/datasets/custom/pseudo_tiles_yolo"
RUNS="$PROJECT_DIR/results/runs"
NAME="p40_pseudo_fold${K}_s${SEED}"
WEIGHTS="$PROJECT_DIR/weights/${NAME}_best.pt"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0

evaluate() {  # $1 = váhy, $2 = tag
    export YOLO26_SEG_WEIGHTS="$1"
    python -u tools/eval_cv.py --methods yolo26_seg --folds 5 --device auto \
        --dataset-root "$SRC" --out-root "$PROJECT_DIR/results/eval_$2"
}

# --- Signály verdiktu modelom foldu (kópia postupu jobs/p28_verdict_cv_p16.sh) ---------------------
if [ "$MODE" = "verdict" ]; then
    [ -f "$WEIGHTS" ] || { echo "CHYBA: chýbajú váhy $WEIGHTS (najprv tréning)"; exit 1; }
    export YOLO26_SEG_WEIGHTS="$WEIGHTS"
    export EFFICIENTNET_CLS_WEIGHTS="$PROJECT_DIR/weights/efficientnet_best.pt"
    export HYBRID_SIGNALS_CACHE="$PROJECT_DIR/results/signals_cache/signals_p40pseudo_fold${K}.json"
    BASE="$PROJECT_DIR/results/signals_cache/signals_p4mix0_fo2.json"   # len výplň ako v P28
    export FOLDS K
    echo "=== P40b verdikt fold $K | $WEIGHTS | $(hostname) ==="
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
    rec["copied_from"] = "signals_p4mix0_fo2 (výplň, NEPOUŽÍVAŤ)"
    keep.append(rec)
json.dump(keep, open(os.environ["HYBRID_SIGNALS_CACHE"], "w", encoding="utf-8"))
print(f"páry foldu na výpočet: {mine}, výplň: {len(keep)}")
PY
    python -u tools/eval_hybrid.py extract 2>&1 | grep -vE ": cached$"
    exit 0
fi

# --- Tréning --------------------------------------------------------------------------------------
[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
[ -f "$BEPLI/data.yaml" ] || { echo "CHYBA: BePLi nie je skonvertované"; exit 1; }
[ -s "$PSEUDO/verdict_folds.tsv" ] || { echo "CHYBA: chýbajú pseudo dlaždice $PSEUDO (najprv p40_pseudo.sh)"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== P40b fold $K | sid $SEED | vynechané scény (${#EXCLUDE[@]}): ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles"
MIX="$CV/fold${K}_mix_bepli_pseudo_s${SEED}"

if [ ! -f "$OURS/data.yaml" ]; then
    python -u tools/build_custom_yolo_dataset.py --tiles \
        --src-root "$SRC" --out-root "$OURS" \
        --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
        --exclude-dirs bonus "${EXCLUDE[@]}"
fi

rm -rf "$MIX"
for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
for SRCSET in "$OURS" "$DWSD" "$BEPLI" "$PSEUDO"; do
    cp "$SRCSET"/images/train/* "$MIX/images/train/"
    cp "$SRCSET"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
done
# Pseudo-snímky, ktorých dvojicu verdiktu hodnotí model tohto foldu, von (únik do verdiktovej CV).
DROPPED=0
while IFS=$'\t' read -r PNAME PFOLDS; do
    case ",$PFOLDS," in
        *",$K,"*) rm -f "$MIX/images/train/${PNAME}__"* "$MIX/labels/train/${PNAME}__"*; DROPPED=$((DROPPED + 1)) ;;
    esac
done < "$PSEUDO/verdict_folds.tsv"
echo "pseudo-snímok vyradených pre fold $K: $DROPPED"
cp "$OURS"/images/val/* "$MIX/images/val/"
cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true

# Kontrola úniku: nič zo scén foldu (naše ani pseudo) v tréningu.
python - "$MIX" "${EXCLUDE[@]}" <<'PY'
import sys, yaml
from pathlib import Path
root, excluded = Path(sys.argv[1]), sys.argv[2:]
tr = [p.name for p in (root / "images/train").iterdir()]
leaks = [n for n in tr if any(n.startswith(f"{e}__") for e in excluded)]
print(f"mix: train {len(tr)} (pseudo {sum(n.startswith('pseudo') for n in tr)}), "
      f"val {len(list((root / 'images/val').iterdir()))}, zo scén foldu {len(leaks)}")
if leaks:
    sys.exit(1)
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
PY

python -u tools/run_yolo_custom_train_v2.py \
    --data "$MIX/data.yaml" \
    --weights "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --model "$PROJECT_DIR/weights/yolo26l-seg.pt" \
    --project "$RUNS" --name "$NAME" \
    --epochs 60 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 \
    --optimizer SGD --lr0 0.01 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }

# Zrútenie tréningu (NaN s AMP pri lr0 0.01): rovnaké kritériá ako tools/audit_training_nan.py.
python - "$RUNS/$NAME/results.csv" <<'PY' || { echo "ZRÚTENÉ: opakovať so sidom $((SEED + 1)): sbatch --array=$K ~/dp/jobs/p40b_pseudo_train.sh $((SEED + 1))"; exit 3; }
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from audit_training_nan import audit_run
r = audit_run(Path(sys.argv[1]))
print(f"audit: epoch {r['epochs']}, najlepšia {r['best_epoch']} (mAP50 {r['best_map50']}), "
      f"NaN v tréningu od {r['first_train_nan_epoch']}, trvalé NaN od {r['terminal_nan_epoch']}, "
      f"pravidlo <= 15: {r['rule_crash']}")
sys.exit(3 if r["rule_crash"] or r["terminal_nan_epoch"] is not None else 0)
PY

cp "$BEST" "$WEIGHTS"
evaluate "$WEIGHTS" "$NAME"
