#!/bin/bash
# P40g: DeepSeek-V4.1-Flash-1017 (MIT, ~750B MoE, 16B aktívnych, natívne obrázky) — najsilnejší
# otvorený model s obrázkami na jednom uzle k 10.11.2026 (Artificial Analysis v5.0.1: 1. medzi
# otvorenými; BenchLM: 4.). Recept vLLM pre H200: TP4, parametre Engram v RAM uzla (cpu_offload).
# Myslenie sa vypína chat_template_kwargs.thinking=false; s myslením temperature 1.0, top_p 0.95.
#SBATCH --job-name=p40g_dsv41
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=16:00:00

source "$HOME/dp/jobs/env.sh"  # PROJECT_DIR pre cesty nižšie (151316: prázdny pri sbatch mimo orchestrátora)
MODEL_KEY=dsv41flash
MODEL="$PROJECT_DIR/models/DeepSeek-V4.1-Flash-1017"
VLLM_BIN="$PROJECT_DIR/envs/vllm033/bin/vllm"
MAX_LEN=131072
START_WAIT=720  # 151314: načítanie 48 súborov ~56 s každý (~45 min) + kompilácia
VLLM_EXTRA="--tokenizer-mode deepseek_v41 --tensor-parallel-size 4 --kv-cache-dtype fp8 --engram-config {\"cpu_offload\":true} --mm-encoder-tp-mode data --reasoning-parser deepseek_v41 --max-num-seqs 16"
PLAIN='{"temperature": 0, "chat_template_kwargs": {"thinking": false}}'
THINK='{"temperature": 1.0, "top_p": 0.95, "chat_template_kwargs": {"thinking": true}}'
set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT | $MODEL_KEY ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
start_server || exit 1
# kód P40f je v samostatnej kópii (~/dp/projekt_p40f, hash 26c4949cfde7): v ~/dp/projekt beží P40e
# s 89e6e31e2128; dáta (páry, foldy, signály, balíky) sú symbolické odkazy na ~/dp/projekt
cd "$HOME/dp/projekt_p40f"
URL="openai:${MODEL_KEY}@http://localhost:$PORT"
A="python -u -m tools.agent_judge --model $URL --split test --workers 8"
# greedy bez myslenia (porovnateľné s Instruct 32B/235B) — všetkých 8 podmienok
for c in S2 S0b M2 C2 S0 S1 M1 C1; do
    run_step $A --condition $c --sampling "$PLAIN"
done
# s myslením podľa karty modelu — hlavné podmienky
for c in S2 S0b; do
    run_step $A --condition $c --tag think --no-json-mode --max-tokens 32768 --sampling "$THINK"
done
echo "=== hotovo, reštartov servera: $RESTARTS ==="
