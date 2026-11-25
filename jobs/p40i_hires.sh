#!/bin/bash
# P40i: vidí agent drobný odpad (ohorky), ak dostane fotografie vo vyššom rozlíšení?
# Balík má fotky zmenšené na 1536 px, model ich dostane na 1280 px a zoom vyrezával z 1536 px.
# Qwen3-VL-32B-Instruct, greedy, JSON režim ako hlavný beh; vLLM 0.33 (0.11 padal na „illegal
# memory access“). Na tom istom serveri aj kontrola bez zmien (tag v033), aby rozdiel nebol vplyv
# verzie vLLM. Kód 51845eafc10b (nové prepínače predvolene vypnuté, správanie P40 sa nemení).
#   S2_v033      kontrola: agent so všetkými nástrojmi ako P40
#   S2_zoomorig  zoom vyrezáva z originálu (do 4032 px)
#   S2_tiles3    + k úvodu páru mriežka 3×3 dlaždíc z originálu pre „pred“ aj „po“ (20 obrázkov)
#   S0b_v033     kontrola: jedno volanie
#   S0b_tiles3   jedno volanie s dlaždicami 3×3
#SBATCH --job-name=p40i_hires
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

source "$HOME/dp/jobs/env.sh"
MODEL_KEY=qwen3vl32b
MODEL="$PROJECT_DIR/models/Qwen3-VL-32B-Instruct"
VLLM_BIN="$PROJECT_DIR/envs/vllm033/bin/vllm"
MM_LIMIT=48   # 2 fotky + 18 dlaždíc + obrázky nástrojov
set -u
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT | $MODEL_KEY ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start_server || exit 1
cd "$HOME/dp/projekt_p40f"
A="python -u -m tools.agent_judge --model openai:${MODEL_KEY}@http://localhost:$PORT --split test --workers 8"
run_step $A --condition S2 --tag v033
run_step $A --condition S2 --tag zoomorig --zoom-original
run_step $A --condition S2 --tag tiles3 --zoom-original --tiles 3
run_step $A --condition S0b --tag v033
run_step $A --condition S0b --tag tiles3 --tiles 3
echo "=== hotovo, reštartov servera: $RESTARTS ==="
wc -l results/agent/runs/openai_qwen3vl32b/*_{v033,zoomorig,tiles3}.jsonl
