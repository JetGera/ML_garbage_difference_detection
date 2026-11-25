#!/bin/bash
# P40e: najväčší model rodiny — Qwen3-VL-235B-A22B-Instruct (MoE, 22B aktívnych), bf16,
# tensor parallel na 4 × H200. Rovnaké podmienky, balíky a zmrazený kód (89e6e31e2128)
# ako 32B; len test. Otázka: pomôže veľkosť modelu — samotnému agentovi aj tímu/reťazcu?
#
#   sbatch ~/dp/jobs/p40e_qwen235b.sh   (posiela jobs/p40e_download_submit.sh po stiahnutí)

#SBATCH --job-name=p40e_q235b
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00

set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base

MODEL_KEY=qwen3vl235b
MODEL="$PROJECT_DIR/models/Qwen3-VL-235B-A22B-Instruct"
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
# 471 GB váh na 4 × 141 GB: KV cache ~25 GB → najviac 8 súbežných dialógov
VLLM_EXTRA="--tensor-parallel-size 4 --max-num-seqs 8"
START_WAIT=360  # načítanie 471 GB zo sieťového úložiska — až 60 min
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start_server || exit 1
grep -m3 -E "KV cache|Maximum concurrency" "$LOG" | cut -c1-200

cd "$HOME/dp/projekt"
URL="openai:${MODEL_KEY}@http://localhost:$PORT"
for c in S0 S0b S2 S1 M2 C2 M1 C1; do
    run_step python -u -m tools.agent_judge --model "$URL" --split test --condition $c --workers 8
done
run_step python -u tools/agent_grounding.py query --model "$URL" --coords rel1000
echo "=== hotovo, reštartov servera: $RESTARTS ==="
