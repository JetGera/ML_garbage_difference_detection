#!/bin/bash
# Odoslanie kódu a job-skriptov na PERUN jedným príkazom, s kontrolou.
#
# Prečo skript a nie scp ručne:
#   1. rsync na stroji nie je a bodové scp vedie k rozchodu verzií —
#      17.09.2026 na klastri zaostávali tri súbory a hodnotenia išli po 52 pároch z 55
#      s maskami v zníženom rozlíšení. Logy to neukazovali.
#   2. .sh súbory z Windows prichádzajú s CRLF a bash padá na `$'\r': command not found`.
#      Tu sa konce riadkov normalizujú automaticky.
#   3. Po odoslaní sa porovná odtlačok kódu — ten istý, aký vypisuje každá úloha.
#
#   bash tools/push_to_cluster.sh
#   bash tools/push_to_cluster.sh --jobs-only

set -eu

REMOTE="${PERUN_REMOTE:-mastke283@login01.perun.tuke.sk}"
PROJEKT="$(cd "$(dirname "$0")/.." && pwd)"
JOBS_ONLY=0
[ "${1:-}" = "--jobs-only" ] && JOBS_ONLY=1

cd "$PROJEKT"

if [ "$JOBS_ONLY" -eq 0 ]; then
    echo "--- kód (launcher, tools, metrics, api) ---"
    tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/dp_code.tgz launcher tools metrics api
    scp -q /tmp/dp_code.tgz "$REMOTE:/tmp/"
    ssh -o BatchMode=yes "$REMOTE" "cd ~/dp/projekt && tar -xzf /tmp/dp_code.tgz && \
        find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null; rm -f /tmp/dp_code.tgz"
    rm -f /tmp/dp_code.tgz
    echo "kód odoslaný"
fi

echo "--- job-skripty ---"
tar -czf /tmp/dp_jobs.tgz -C jobs .
scp -q /tmp/dp_jobs.tgz "$REMOTE:/tmp/"
# CRLF odstraňujeme na mieste: Windows konce riadkov robia skript nespustiteľným, a chyba
# ("$'\r': command not found") vyzerá, akoby bol vinný samotný skript.
ssh -o BatchMode=yes "$REMOTE" "mkdir -p ~/dp/jobs && cd ~/dp/jobs && tar -xzf /tmp/dp_jobs.tgz && \
    sed -i 's/\r\$//' *.sh && chmod +x *.sh && rm -f /tmp/dp_jobs.tgz && \
    for f in *.sh; do bash -n \"\$f\" || echo \"SYNTAX: \$f\"; done"
rm -f /tmp/dp_jobs.tgz
echo "job-skripty odoslané"

echo
echo "--- kontrola odtlačku kódu ---"
python tools/code_fingerprint.py --remote "$REMOTE" 2>/dev/null | tail -4 \
    || echo "kontrolu sa nedá vykonať (python nie je v PATH) — spustiť ručne: python tools/code_fingerprint.py --remote $REMOTE"
