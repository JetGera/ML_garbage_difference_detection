#!/bin/bash
# P40e: na login uzle stiahne Qwen3-VL-235B-A22B-Instruct (471 GB) a potom odošle job
# (opakuje, kým nie je voľné miesto v limite účtu). Nezávisí od notebooku:
#   nohup setsid bash ~/dp/jobs/p40e_download_submit.sh > ~/dp/logs/p40e_download.log 2>&1 &
set -u
source "$HOME/dp/jobs/env.sh"
MODEL_DIR="$PROJECT_DIR/models/Qwen3-VL-235B-A22B-Instruct"
for attempt in 1 2 3 4 5; do
    "$PROJECT_DIR/envs/vllm/bin/huggingface-cli" download Qwen/Qwen3-VL-235B-A22B-Instruct \
        --local-dir "$MODEL_DIR" --max-workers 16 && break
    echo "$(date '+%F %T') sťahovanie zlyhalo (pokus $attempt), znova o 60 s"; sleep 60
done
n=$(ls "$MODEL_DIR"/model-*.safetensors 2>/dev/null | wc -l)
echo "$(date '+%F %T') stiahnuté: $n súborov váh, $(du -sh "$MODEL_DIR" | cut -f1)"
[ -f "$MODEL_DIR/config.json" ] || { echo "CHYBA: chýba config.json"; exit 1; }
cd "$HOME/dp/logs" || exit 1
until out=$(sbatch "$HOME/dp/jobs/p40e_qwen235b.sh" 2>&1) && echo "$out" | grep -q Submitted; do sleep 300; done
echo "$(date '+%F %T') $out"
