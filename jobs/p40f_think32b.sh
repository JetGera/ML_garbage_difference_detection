#!/bin/bash
# P40f-b: S2 Qwen3-VL-32B-Thinking na vLLM 0.33 — vo vLLM 0.11 (151282) server 4× spadol na
# „CUDA illegal memory access“ (gpu07, nie len gpu26) vždy 2–3 min po reštarte pri zvyšných pároch S2;
# čiastočný beh je odložený v S2_vllm011_partial.jsonl. Ostatné nastavenia ako p40f_think32.sh.
# vLLM 0.11 (envs/vllm), reasoning parser deepseek_r1 (šablóna otvára <think> už v prompte).
# Vzorkovanie podľa karty modelu: temperature 1.0, top_p 0.95, top_k 20; bez JSON režimu.
#SBATCH --job-name=p40f_think32b
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00

source "$HOME/dp/jobs/env.sh"  # PROJECT_DIR pre cesty nižšie (151316: prázdny pri sbatch mimo orchestrátora)
MODEL_KEY=qwen3vl32bthink
MODEL="$PROJECT_DIR/models/Qwen3-VL-32B-Thinking"
VLLM_BIN="$PROJECT_DIR/envs/vllm033/bin/vllm"
VLLM_EXTRA="--reasoning-parser deepseek_r1"
THINK='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT | $MODEL_KEY ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start_server || exit 1
cd "$HOME/dp/projekt_p40f"
A="python -u -m tools.agent_judge --model openai:${MODEL_KEY}@http://localhost:$PORT --split test --workers 8"
for c in S2; do
    run_step $A --condition $c --no-json-mode --max-tokens 24576 --sampling "$THINK"
done
echo "=== hotovo, reštartov servera: $RESTARTS ==="
