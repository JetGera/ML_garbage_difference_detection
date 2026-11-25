#!/bin/bash
# P40c: znova masky YOLO foldov pre grounding (prvá verzia binarizovala farebné plátno
# inštancií cez max kanálu > 127 a tmavé farby zmizli). Obrázky sú rovnaké, Qwen sa nepýta znova.
#SBATCH --job-name=p40c_gprep
#SBATCH --output=%x_%j.out
#SBATCH --partition=gpu_short
#SBATCH --account=perun26011508
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -eu
source "$HOME/dp/jobs/env.sh"
conda activate projekt-base
cd "$HOME/dp/projekt"
python -u tools/agent_grounding.py prepare --force 2>&1 | grep -v -i warn
