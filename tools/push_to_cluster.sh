#!/bin/bash
# Отправка кода и job-скриптов на PERUN одной командой, с проверкой.
#
# Зачем скрипт, а не scp руками:
#   1. rsync на машине нет, а точечный scp приводит к расхождению версий —
#      17.09.2026 на кластере три файла отставали, и оценки шли по 52 парам из 55
#      с масками в пониженном разрешении. Логи этого не показывали.
#   2. .sh-файлы с Windows приезжают с CRLF, и bash падает на `$'\r': command not found`.
#      Здесь переносы строк нормализуются автоматически.
#   3. После отправки сверяется отпечаток кода — тот же, что печатает каждая задача.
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
    echo "--- код (launcher, tools, metrics, api) ---"
    tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/dp_code.tgz launcher tools metrics api
    scp -q /tmp/dp_code.tgz "$REMOTE:/tmp/"
    ssh -o BatchMode=yes "$REMOTE" "cd ~/dp/projekt && tar -xzf /tmp/dp_code.tgz && \
        find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null; rm -f /tmp/dp_code.tgz"
    rm -f /tmp/dp_code.tgz
    echo "код отправлен"
fi

echo "--- job-скрипты ---"
tar -czf /tmp/dp_jobs.tgz -C jobs .
scp -q /tmp/dp_jobs.tgz "$REMOTE:/tmp/"
# CRLF снимаем на месте: Windows-переносы делают скрипт незапускаемым, а ошибка
# ("$'\r': command not found") выглядит так, будто виноват сам скрипт.
ssh -o BatchMode=yes "$REMOTE" "mkdir -p ~/dp/jobs && cd ~/dp/jobs && tar -xzf /tmp/dp_jobs.tgz && \
    sed -i 's/\r\$//' *.sh && chmod +x *.sh && rm -f /tmp/dp_jobs.tgz && \
    for f in *.sh; do bash -n \"\$f\" || echo \"СИНТАКСИС: \$f\"; done"
rm -f /tmp/dp_jobs.tgz
echo "job-скрипты отправлены"

echo
echo "--- сверка отпечатка кода ---"
python tools/code_fingerprint.py --remote "$REMOTE" 2>/dev/null | tail -4 \
    || echo "сверку не выполнить (нет python в PATH) — запустить вручную: python tools/code_fingerprint.py --remote $REMOTE"
