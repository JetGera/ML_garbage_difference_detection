#!/bin/bash
# Spoločné premenné prostredia pre všetky úlohy na PERUN.
# Pripájať ako prvý riadok po #SBATCH:  source ~/dp/jobs/env.sh
#
# Prečo: HOME má kvótu 500 GB a jeho .config sa ukázal ako nezapisovateľný,
# preto všetky cache a nastavenia knižníc presmerovávame na PROJECT.

export PROJECT_DIR=/mnt/project/perun26011508

# Cache váh. Bez nich každá úloha sťahuje modely odznova.
export TORCH_HOME="$PROJECT_DIR/cache/torch"
export HF_HOME="$PROJECT_DIR/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"

# Ultralytics zapisuje settings.json a datasety; ~/.config nie je zapisovateľný,
# bez tejto premennej by sa zapisovalo do /tmp a medzi úlohami by sa stratilo.
export YOLO_CONFIG_DIR="$PROJECT_DIR/cache/ultralytics"

# Matplotlib a ďalší používatelia ~/.cache.
export MPLCONFIGDIR="$PROJECT_DIR/cache/matplotlib"
export XDG_CACHE_HOME="$PROJECT_DIR/cache/xdg"

mkdir -p "$TORCH_HOME" "$HF_HUB_CACHE" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

# Vlákna podľa pridelených jadier, inak OpenMP zaberie všetkých 128 a bude súperiť samo so sebou.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export KMP_DUPLICATE_LIB_OK=TRUE

# Conda
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi

# Odtlačok kódu: krátky hash zo všetkých .py súborov projektu. Vypisuje sa v každom logu,
# takže z výsledku je vždy vidieť, akým kódom vznikol.
#
# Prečo: 17.09.2026 sa zistilo, že na klastri zaostávali tri súbory za lokálnymi —
# vyhľadávanie párov videlo 52 scén namiesto 55 a rozpočet masiek bol 400 MB namiesto 2 GB, preto
# sa masky na hustých scénach počítali v zníženom rozlíšení. Všetky behy P1-P4 išli
# s týmto a nebolo to ako spozorovať: logy nezaznamenávali verziu kódu.
if [ -d "$HOME/dp/projekt" ]; then
    export CODE_FINGERPRINT=$(cd "$HOME/dp/projekt" &&         find launcher tools metrics api -name '*.py' -not -path '*__pycache__*' 2>/dev/null         | LC_ALL=C sort | xargs md5sum 2>/dev/null | LC_ALL=C sort | md5sum | cut -c1-12)
    echo "kód: $CODE_FINGERPRINT  (porovnať s výstupom tools/code_fingerprint.py lokálne)"
fi
