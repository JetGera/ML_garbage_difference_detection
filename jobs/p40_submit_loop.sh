#!/bin/bash
# P40: odošle joby, keď sa uvoľní miesto v limite účtu (4 joby; P38 inej relácie ich zaberá).
# Beží na login uzle cez nohup, aby nezávisel od notebooku:
#   nohup setsid bash ~/dp/jobs/p40_submit_loop.sh p40b_robust p40c_qwen7b > ~/dp/logs/p40_submit_loop.log 2>&1 &
cd "$HOME/dp/logs" || exit 1
for job in "$@"; do
    until out=$(sbatch "$HOME/dp/jobs/$job.sh" 2>&1) && echo "$out" | grep -q Submitted; do
        sleep 300
    done
    echo "$(date '+%F %T') $job: $out"
done
echo "$(date '+%F %T') všetko odoslané"
