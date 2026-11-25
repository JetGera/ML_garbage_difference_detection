#!/bin/bash
# P40: na PERUN pošle LEN kód agenta a balíky párov — nie celý launcher/tools.
#
# Prečo nie push_to_cluster.sh: ten kopíruje celý launcher/tools/metrics/api a mohol by
# do bežiaceho poľa inej session (P38) zaniesť jej neodoslané zmeny. Agent potrebuje len
# tools/agent_judge, tools/eval_agent.py a results/agent/bundles; všetko sú nové súbory,
# nič existujúce sa neprepíše. Job-skripty idú cez `push_to_cluster.sh --jobs-only`.
#
#   bash tools/push_agent_p40.sh

set -eu
REMOTE="${PERUN_REMOTE:-mastke283@login01.perun.tuke.sk}"
cd "$(dirname "$0")/.."

tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/dp_p40.tgz \
    tools/agent_judge tools/eval_agent.py tools/agent_bundle.py results/agent/bundles ${P40_EXTRA:-}
ls -la /tmp/dp_p40.tgz
scp -q /tmp/dp_p40.tgz "$REMOTE:/tmp/"
ssh -o BatchMode=yes "$REMOTE" "cd ~/dp/projekt && tar -xzf /tmp/dp_p40.tgz && rm -f /tmp/dp_p40.tgz && \
    ls results/agent/bundles | wc -l"
rm -f /tmp/dp_p40.tgz
echo "P40 odoslané"
