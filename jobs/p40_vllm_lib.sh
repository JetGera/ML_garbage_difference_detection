#!/bin/bash
# P40: spoločné funkcie job-skriptov s vLLM — štart servera a beh s reštartom po páde.
#
# 149135 (H200, gpu26): vLLM 0.11.0 s Qwen3-VL-32B spadol po ~50 pároch na
# „CUDA error: an illegal memory access“ a zvyšok jobu dostával „Connection refused“.
# Preto `run_step` pri neúspechu (agent končí kódom 3 po niekoľkých chybách za sebou)
# server zastaví, spustí znova a krok zopakuje; hotové páry sa preskočia (resume).
#
#   source "$HOME/dp/jobs/p40_vllm_lib.sh"
#   MODEL=... MODEL_KEY=... PORT=... start_server
#   run_step python -u -m tools.agent_judge ...

SERVER=""
RESTARTS=0

start_server() {
    LOG="$HOME/dp/logs/p40_vllm_${SLURM_JOB_ID:-local}_r${RESTARTS}.log"
    mkdir -p "$(dirname "$LOG")"
    # VLLM_BIN: P40f+ (DeepSeek V4.1, Qwen3.8) potrebujú vLLM 0.33 v envs/vllm033.
    # FlashInfer tam pri štarte JIT-kompiluje jadrá a hľadá nvcc (151313 spadol: „Could not
    # find nvcc“); nvcc 13.5 a ninja sú v tom venv z pip, treba len CUDA_HOME a PATH.
    case "${VLLM_BIN:-}" in
        */vllm033/*)
            export CUDA_HOME="$PROJECT_DIR/envs/vllm033/lib/python3.11/site-packages/nvidia/cu13"
            export PATH="$PROJECT_DIR/envs/vllm033/bin:$CUDA_HOME/bin:$PATH"
            # JIT vzorkovača FlashInfer padá aj s nvcc 13.2 (151320: ld) → vzorkovač PyTorch;
            # greedy výsledok rovnaký, pri vzorkovaní rovnaké rozdelenie, iná len implementácia
            export VLLM_USE_FLASHINFER_SAMPLER=0 ;;
            # 151329 (DeepSeek, TP4): JIT trtllm_mnnvl_comm → „ld: cannot find -lcudart“; pip
            # balík cu13 nemá lib64/, libcudart.so ani lib64/stubs/libcuda.so. Doplnené ručne
            # v envs/vllm033 (10.11.2026): lib64 -> lib, libcudart.so -> .so.13, prázdny stub
            # libcuda.so so soname libcuda.so.1 (pri behu sa načíta skutočný ovládač).
    esac
    "${VLLM_BIN:-$PROJECT_DIR/envs/vllm/bin/vllm}" serve "$MODEL" --served-model-name "$MODEL_KEY" --port "$PORT" \
        --max-model-len "${MAX_LEN:-65536}" --limit-mm-per-prompt "{\"image\": ${MM_LIMIT:-24}}" --gpu-memory-utilization 0.90 \
        --seed 0 ${VLLM_EXTRA:-} > "$LOG" 2>&1 &
    SERVER=$!
    trap 'kill $SERVER 2>/dev/null || true' EXIT
    for _ in $(seq 1 "${START_WAIT:-120}"); do  # po 10 s
        curl -sf "http://localhost:$PORT/health" > /dev/null && { echo "vLLM beží (štart $RESTARTS, $LOG)"; return 0; }
        kill -0 "$SERVER" 2>/dev/null || { echo "CHYBA: vLLM spadol pri štarte"; tail -50 "$LOG"; return 1; }
        sleep 10
    done
    echo "CHYBA: vLLM nenaštartoval"; tail -50 "$LOG"; return 1
}

restart_server() {
    RESTARTS=$((RESTARTS + 1))
    echo "== reštart vLLM č. $RESTARTS ($(date +%T))"
    grep -m3 -E "illegal memory|Error|error:" "$LOG" | cut -c1-300 || true
    kill "$SERVER" 2>/dev/null || true
    wait "$SERVER" 2>/dev/null || true
    sleep 15
    start_server
}

# run_step <príkaz…>: zopakuje príkaz (s reštartom servera) najviac 4×, kým neskončí nulou.
run_step() {
    for attempt in 1 2 3 4; do
        if ! curl -sf "http://localhost:$PORT/health" > /dev/null; then
            restart_server || return 1
        fi
        "$@" && return 0
        echo "== krok zlyhal (pokus $attempt): $*"
        restart_server || return 1
    done
    echo "CHYBA: krok sa nepodaril ani na 4. pokus: $*"
    return 1
}
