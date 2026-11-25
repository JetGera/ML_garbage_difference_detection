#!/bin/bash
# P40: agentný sudca s Qwen cez vLLM na jednom H200.
#
# Spustí OpenAI-kompatibilný server vLLM s modelom, počká na /health a pustí podmienky
# `python -m tools.agent_judge` (8 párov naraz). Nástroje čítajú len balíky
# results/agent/bundles/ (postavené lokálne cez tools/agent_bundle.py a skopírované sem) —
# žiadny náš model sa tu nespúšťa. Výstup: results/agent/runs/openai_<model>/<podmienka>.jsonl;
# hotové páry sa pri opakovaní preskočia.
#
#   MODEL_KEY=qwen3vl32b SPLIT=dev  CONDITIONS="S0 S0b S1 S2 M1 M2" sbatch ~/dp/jobs/p40_agent_qwen.sh
#   MODEL_KEY=qwen3vl32b SPLIT=test CONDITIONS="S0 S0b S1 S2 M1 M2" sbatch ~/dp/jobs/p40_agent_qwen.sh
#   MODEL_KEY=qwen25vl7b SPLIT=test CONDITIONS="S0 S2"              sbatch ~/dp/jobs/p40_agent_qwen.sh
#   EXTRA="--drop-tools litter_visibility --tag no_fov" CONDITIONS=S2 ... (leave-one-tool-out)

#SBATCH --job-name=p40_agent
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base

MODEL_KEY="${MODEL_KEY:-qwen3vl32b}"
SPLIT="${SPLIT:-dev}"
CONDITIONS="${CONDITIONS:-S0 S0b S1 S2 M1 M2}"
EXTRA="${EXTRA:-}"
# Port podľa jobu: dva joby na jednom uzle (148580 + 148581) inak zdieľali 8000 a agent 7B
# sa pýtal servera 32B (404 „model does not exist“).
PORT="${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}"
case "$MODEL_KEY" in
    qwen3vl32b) MODEL="$PROJECT_DIR/models/Qwen3-VL-32B-Instruct" ;;
    qwen25vl7b) MODEL="$PROJECT_DIR/models/Qwen2.5-VL-7B-Instruct" ;;
    *) echo "CHYBA: neznámy MODEL_KEY $MODEL_KEY"; exit 1 ;;
esac
[ -f "$MODEL/config.json" ] || { echo "CHYBA: chýba model $MODEL (jobs/p40_vllm_setup.sh)"; exit 1; }
[ -d "$HOME/dp/projekt/results/agent/bundles" ] || { echo "CHYBA: chýbajú balíky párov"; exit 1; }

echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | $MODEL_KEY | $SPLIT | $CONDITIONS $EXTRA ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LOG="$HOME/dp/logs/p40_vllm_${SLURM_JOB_ID:-local}.log"
mkdir -p "$(dirname "$LOG")"
"$PROJECT_DIR/envs/vllm/bin/vllm" serve "$MODEL" --served-model-name "$MODEL_KEY" --port "$PORT" \
    --max-model-len 65536 --limit-mm-per-prompt '{"image": 24}' --gpu-memory-utilization 0.90 \
    --seed 0 > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
    if curl -sf "http://localhost:$PORT/health" > /dev/null; then break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "CHYBA: vLLM spadol"; tail -50 "$LOG"; exit 1; fi
    sleep 10
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { echo "CHYBA: vLLM nenaštartoval"; tail -50 "$LOG"; exit 1; }
echo "vLLM beží ($(grep -m1 -o 'vLLM API server version [0-9.]*' "$LOG" || true))"

cd "$HOME/dp/projekt"
# shellcheck disable=SC2086
python -u -m tools.agent_judge --model "openai:${MODEL_KEY}@http://localhost:$PORT" \
    --split "$SPLIT" --condition $CONDITIONS --workers 8 $EXTRA
