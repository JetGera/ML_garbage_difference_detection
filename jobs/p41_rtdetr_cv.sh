#!/bin/bash
# P41-RTDETR (zatiaľ neodoslané): RT-DETR-l proti YOLO26-seg p16 na malom odpade, CV po scénach.
# (Číslo 41 zdieľa s p41_ext_pretrain.sh; mená behov/váh p41_rtdetr_* sa neprekrývajú.)
#
# Prečo: RoLID-11K uvádza, že transformerové detektory (RT-DETR, DINO) na drobnom odpade pri ceste
# prekonávajú YOLO o ~25 bodov AP50. Naše zlyhanie sú drobné ohorky v tráve (scény 43, 45, 19, 40, 47).
# Porovnanie je férové, len ak má RT-DETR všetko ostatné rovnaké ako p16 v P27:
#   - tie isté foldy (results/cv/folds.json) a tie isté dlaždice foldu (datasets/cv/fold<K>_tiles z P24/P27),
#   - tie isté dáta: naše dlaždice + DWSD train + BePLi train, val len naše,
#   - 60 epôch, 1280 px, batch 16, augmentácie p16 (copy-paste 0.3, scale 0.6, degrees 8, mosaic,
#     close_mosaic 20, cos_lr, AMP),
#   - odlišný je len optimalizátor: AdamW lr 1e-4, wd 1e-4 (odporúčaný pre RT-DETR; SGD 0.01 transformer rozbije).
# Štítky ostávajú polygónové: Ultralytics ich v úlohe detect prevedie na boxy sám (segments2boxes),
# žiadny existujúci dataset sa nemení. Mix sa skladá do NOVÉHO priečinka fold<K>_rtdetr_mix
# (obrázky ako pevné odkazy, štítky kópie).
# Hodnotenie: tools/exp_rtdetr_small.py (záchyt komponentov GT podľa veľkosti, FP boxy na „po“,
# box AP50 na dlaždiciach odložených scén), len scény foldu.
#
# Úlohy 0–4 = tréning + hodnotenie RT-DETR-l vo folde K.
# Úloha 5 = YOLO26 p16 foldy (zdravé behy P27: fold 0 sid 1, fold 1 sid 2, ostatné sid 0; sid 0 foldov
# 0 a 1 sa zrútil) tým istým hodnotiacim kódom — referencia (baseline). Lokálne dobehol len fold 0.
# Zrútený tréning (NaN / najlepšia epocha <= 15) sa opakuje s iným sidom:
#   sbatch --array=K ~/dp/jobs/p41_rtdetr_cv.sh 1
# Štítky: predvolene polygóny (Ultralytics z nich robí boxy a ponechá copy-paste ako p16);
# LABELS=detect použije tools/convert_seg_to_detect.py (čisté boxy, copy-paste bez účinku):
#   sbatch --export=ALL,LABELS=detect --array=0-4%2 ~/dp/jobs/p41_rtdetr_cv.sh
#
#   sbatch --array=0-5%2 ~/dp/jobs/p41_rtdetr_cv.sh
#
# Pred odoslaním: na klaster patrí aj weights/third_party/rtdetr/rtdetr-l.pt (do $PROJECT_DIR/weights/third_party/rtdetr/),
# tools/exp_rtdetr_small.py, tools/run_rtdetr_train.py, tools/convert_seg_to_detect.py
# a results/conformal/derived_afters.json; ostatné (launcher/, folds.json, dlaždice foldov P27,
# dwsd_yolo, bepli_yolo, váhy p27_cv_fold*_p16full_s*_best.pt) tam už sú z P27.
# Odhad: YOLO26-l p16 fold trval 7430 s (2.06 h, H200, 60 ep.); RT-DETR-l pri 1280 ~1.5–2.5×
# → 3–5 h na fold, 5 foldov ≈ 15–25 GPU-h + hodnotenie ~1 h; limit 10 h s rezervou.

#SBATCH --job-name=p41_rtdetr
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"

K=$SLURM_ARRAY_TASK_ID
SEED="${1:-0}"
SRC="$PROJECT_DIR/datasets/Dataset/!masks_for_training"
FOLDS="$HOME/dp/projekt/results/cv/folds.json"
DWSD="$PROJECT_DIR/datasets/external/dwsd_yolo"
BEPLI="$PROJECT_DIR/datasets/external/bepli_yolo"
RUNS="$PROJECT_DIR/results/runs"
RTDETR_PT="$PROJECT_DIR/weights/third_party/rtdetr/rtdetr-l.pt"
HELDOUT="$HOME/dp/projekt/datasets/exp_rtdetr/heldout_tiles"
export YOLO26_HUGE_FILTER=0
export YOLO26_LARGE_BLOB_FILTERS=0
# Pri trvalom NaN (AMP) tréning zastaviť hneď, best.pt ostane z poslednej zdravej epochy.
export YOLO_NAN_GUARD=stop

[ -f "$FOLDS" ] || { echo "CHYBA: chýba $FOLDS"; exit 1; }
[ -f results/conformal/derived_afters.json ] || echo "POZOR: chýba derived_afters.json — FP na „po“ aj z generovaných"

# Dlaždice všetkých scén pre AP50 (každý fold si z nich vyberie svoje); stavia ich len jedna úloha.
mkdir -p "$HOME/dp/projekt/datasets" "$(dirname "$HELDOUT")"   # na klastri priečinok datasets/ v kóde neexistuje
(
    flock 9
    if [ ! -f "$HELDOUT/data.yaml" ]; then
        python -u tools/build_custom_yolo_dataset.py --tiles \
            --src-root "$SRC" --out-root "$HELDOUT" \
            --train 0.0 --val 1.0 --empty-ratio 0.15 --after-negatives 0 --exclude-dirs bonus
    fi
) 9>"$HOME/dp/projekt/datasets/.p41_heldout.lock"

evaluate() {  # $1 = arch, $2 = tag, $3 = vzor váh, $4.. = sidy foldov, foldy v $FOLD_LIST
    local arch="$1" tag="$2" pattern="$3"; shift 3
    python -u tools/exp_rtdetr_small.py run --arch "$arch" --tag "$tag" \
        --weights "$pattern" --seeds "$@" --folds $FOLD_LIST \
        --dataset-root "$SRC" --device 0
}

if [ "$K" -eq 5 ]; then
    echo "=== referencia: YOLO26 p16 foldy P27 tým istým hodnotením ==="
    FOLD_LIST="0 1 2 3 4" evaluate yolo26 yolo26_p16_cv_h200 \
        "$PROJECT_DIR/weights/p27_cv_fold{k}_p16full_s{seed}_best.pt" 1 2 0 0 0
    exit 0
fi

[ -f "$BEPLI/data.yaml" ] || { echo "CHYBA: BePLi nie je skonvertované"; exit 1; }
[ -f "$RTDETR_PT" ] || { echo "CHYBA: chýba $RTDETR_PT"; exit 1; }
mapfile -t EXCLUDE < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1], encoding='utf-8'))['folds'][int(sys.argv[2])]['folders']))" "$FOLDS" "$K")
echo "=== fold $K | sid $SEED | vynechané scény (${#EXCLUDE[@]}): ${EXCLUDE[*]} | $(hostname) ==="

CV="$PROJECT_DIR/datasets/cv"
OURS="$CV/fold${K}_tiles"
SFX=""; [ "$SEED" != "0" ] && SFX="_s$SEED"
MIX="$CV/fold${K}_rtdetr_mix$SFX"
NAME="p41_rtdetr_fold${K}_s${SEED}"

if [ ! -f "$OURS/data.yaml" ]; then
    # Rovnaký nástroj a parametre ako P24/P27, aby dlaždice foldu boli totožné.
    python -u tools/build_custom_yolo_dataset.py --tiles \
        --src-root "$SRC" --out-root "$OURS" \
        --train 0.8 --val 0.2 --empty-ratio 0.15 --after-negatives 300 \
        --exclude-dirs bonus "${EXCLUDE[@]}"
fi
# Kontrola úniku aj pri prevzatých dlaždiciach.
python - "$OURS" "${EXCLUDE[@]}" <<'PY'
import sys
from pathlib import Path
root, excluded = Path(sys.argv[1]), sys.argv[2:]
names = [p.name for p in (root / "images").rglob("*.jpg")]
leaks = [n for n in names if any(n.startswith(f"{e}__") for e in excluded)]
print(f"dlaždíc: {len(names)}, zo scén foldu: {len(leaks)}")
sys.exit(1 if leaks or not names else 0)
PY

# Vlastný mix (obrázky ako pevné odkazy — bez kópie BePLi; štítky kópie, cache sa píše sem).
rm -rf "$MIX"
for sp in train val; do mkdir -p "$MIX/images/$sp" "$MIX/labels/$sp"; done
link() { cp -l "$@" 2>/dev/null || cp "$@"; }
for SRCSET in "$OURS" "$DWSD" "$BEPLI"; do
    link "$SRCSET"/images/train/* "$MIX/images/train/"
    cp "$SRCSET"/labels/train/* "$MIX/labels/train/" 2>/dev/null || true
done
link "$OURS"/images/val/* "$MIX/images/val/"
cp "$OURS"/labels/val/* "$MIX/labels/val/" 2>/dev/null || true
python - "$MIX" <<'PY'
import sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
(root / "data.yaml").write_text(yaml.safe_dump({
    "path": str(root), "train": "images/train", "val": "images/val",
    "names": {0: "trash"}}, sort_keys=False), encoding="utf-8")
print(f"mix: train {len(list((root / 'images/train').iterdir()))}, val {len(list((root / 'images/val').iterdir()))}")
PY

DATA="$MIX/data.yaml"
if [ "${LABELS:-seg}" = "detect" ]; then
    rm -rf "${MIX}_det"
    python -u tools/convert_seg_to_detect.py --src "$MIX" --dst "${MIX}_det"
    DATA="${MIX}_det/data.yaml"
    NAME="${NAME}_det"
fi

python -u tools/run_rtdetr_train.py \
    --data "$DATA" --model "$RTDETR_PT" \
    --project "$RUNS" --name "$NAME" \
    --epochs 60 --batch 16 --imgsz 1280 \
    --workers "$SLURM_CPUS_PER_TASK" --device 0 --seed "$SEED"

BEST="$RUNS/$NAME/weights/best.pt"
[ -f "$BEST" ] || { echo "CHYBA: tréning nevytvoril $BEST"; exit 1; }
cp "$BEST" "$PROJECT_DIR/weights/${NAME}_best.pt"
# Stĺpec mAP50(B) sa hľadá podľa názvu (RT-DETR má iné poradie stĺpcov ako YOLO-seg).
python - "$RUNS/$NAME/results.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
key = next(k for k in rows[0] if "mAP50(B)" in k)
best = max(rows, key=lambda r: float(r[key]))
print(f"najlepší mAP50(B)={float(best[key]):.4f} v epoche {best['epoch'].strip()} z {len(rows)}"
      + ("  POZOR: <= 15, pravdepodobne zrútený" if int(best['epoch']) <= 15 else ""))
PY

TAG="rtdetr_l_cv"; [ "${LABELS:-seg}" = "detect" ] && TAG="rtdetr_l_det_cv"
FOLD_LIST="$K" evaluate rtdetr "$TAG" "$PROJECT_DIR/weights/${NAME}_best.pt" \
    "$SEED" "$SEED" "$SEED" "$SEED" "$SEED"
# Súhrn po dobehnutí všetkých foldov (lokálne alebo tu):
#   python tools/exp_rtdetr_small.py summary --runs results/exp_rtdetr/yolo26_p16_cv_h200 results/exp_rtdetr/rtdetr_l_cv
