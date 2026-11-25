#!/bin/bash
# P40c: pomôže tím expertov alebo reťazec SLABŠIEMU modelu? (Qwen2.5-VL-7B, test)
#
# Hypotéza z P40: 7B sa v dlhom dialógu s obrázkami rozpadá (S2: 28/109 nečitateľných),
# krátke úzke otázky expertov by mu mohli pomôcť, hoci 32B nepomohli. Doteraz 7B: S0, S2.
# Tu doplní S0b, S1, M1, M2, C1, C2 + rámiky odpadu (grounding, súradnice abs28).
# Zmrazený kód 89e6e31e2128, rovnaké balíky ako 32B.
#
#   sbatch ~/dp/jobs/p40c_qwen7b.sh

#SBATCH --job-name=p40c_qwen7b
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00

set -u
source "$HOME/dp/jobs/env.sh"
source "$HOME/dp/jobs/p40_vllm_lib.sh"
conda activate projekt-base

MODEL_KEY=qwen25vl7b
MODEL="$PROJECT_DIR/models/Qwen2.5-VL-7B-Instruct"
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "=== Job ${SLURM_JOB_ID:-mimo SLURM} na $(hostname) | port $PORT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start_server || exit 1

cd "$HOME/dp/projekt"
URL="openai:${MODEL_KEY}@http://localhost:$PORT"
for c in S0b M1 C1 S1 M2 C2; do
    run_step python -u -m tools.agent_judge --model "$URL" --split test --condition $c --workers 8
done
[ -f results/agent/grounding/manifest.json ] && run_step python -u tools/agent_grounding.py query --model "$URL" --coords abs28
echo "=== hotovo, reštartov servera: $RESTARTS ==="
