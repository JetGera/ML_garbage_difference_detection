#!/bin/bash
# P40f–h na login uzle (nohup): stiahne modely, nainštaluje vLLM 0.33 a odošle joby,
# keď je voľné miesto v limite účtu. Nezávisí od notebooku.
#   nohup setsid bash ~/dp/jobs/p40f_orchestrate.sh > ~/dp/logs/p40f_orchestrate.log 2>&1 &
set -u
source "$HOME/dp/jobs/env.sh"
HF="$PROJECT_DIR/envs/vllm/bin/huggingface-cli"
log() { echo "$(date '+%F %T') $*"; }
submit() {  # submit <job>: opakuje, kým sbatch neprijme (limit 4 joby)
    until out=$(cd "$HOME/dp/logs" && sbatch "$HOME/dp/jobs/$1.sh" 2>&1) && echo "$out" | grep -q Submitted; do sleep 300; done
    log "$1: $out"
}
download() {  # download <repo> <dir>
    for attempt in 1 2 3 4 5; do
        "$HF" download "$1" --local-dir "$PROJECT_DIR/models/$2" --max-workers 16 > /dev/null 2>&1 && break
        log "sťahovanie $1 zlyhalo (pokus $attempt)"; sleep 60
    done
    log "stiahnuté $1: $(du -sh "$PROJECT_DIR/models/$2" | cut -f1)"
}
[ -f "$PROJECT_DIR/envs/vllm033/OK" ] || submit p40f_setup
download Qwen/Qwen3-VL-32B-Thinking Qwen3-VL-32B-Thinking
submit p40f_think32
download Qwen/Qwen3.8-27B Qwen3.8-27B
download deepseek-ai/DeepSeek-V4.1-Flash-1017 DeepSeek-V4.1-Flash-1017
for i in $(seq 1 72); do [ -f "$PROJECT_DIR/envs/vllm033/OK" ] && break; sleep 300; done
[ -f "$PROJECT_DIR/envs/vllm033/OK" ] || { log "CHYBA: vLLM 0.33 sa nenainštaloval (logs/p40f_setup_*.out)"; exit 1; }
submit p40h_qwen38
submit p40g_dsv41
log "všetko odoslané"
