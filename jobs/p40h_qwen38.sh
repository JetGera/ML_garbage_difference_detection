#!/bin/bash
# P40h: Qwen3.8-27B (Apache 2.0, 27B dense, natívne obrázky, 14.08.2026) — nová generácia Qwen
# na jednej H200; porovnanie s Qwen3-VL-32B. Myslenie je predvolene zapnuté: vypína sa
# chat_template_kwargs.enable_thinking=false; s myslením temperature 1.0, top_p 0.95, top_k 20.
#SBATCH --job-name=p40h_qwen38
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00

source "$HOME/dp/jobs/env.sh"  # PROJECT_DIR pre cesty nižšie (151316: prázdny pri sbatch mimo orchestrátora)
MODEL_KEY=qwen38_27b
MODEL="$PROJECT_DIR/models/Qwen3.8-27B"
VLLM_BIN="$PROJECT_DIR/envs/vllm033/bin/vllm"
MAX_LEN=131072
VLLM_EXTRA="--reasoning-parser qwen3 --mm-encoder-tp-mode data"
PLAIN='{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
THINK='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"enable_thinking": true}}'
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
