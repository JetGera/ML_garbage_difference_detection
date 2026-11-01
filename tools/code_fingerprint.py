"""Отпечаток кодовой базы — тот же хеш, что печатает jobs/env.sh на кластере.

Сверка одной командой отвечает на вопрос «кластер считает тем же кодом, что у меня?».
Расхождение здесь означает, что кластерные числа получены другим кодом и с локальными
несравнимы — ровно та ошибка, из-за которой оценки шли по 52 парам из 55.

    python tools/code_fingerprint.py
    python tools/code_fingerprint.py --verbose    # с разбивкой по файлам
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKED = ("launcher", "tools", "metrics", "api")


def files() -> list[Path]:
    out: list[Path] = []
    for sub in TRACKED:
        base = ROOT / sub
        if base.is_dir():
            out += [p for p in base.rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(out, key=lambda p: p.relative_to(ROOT).as_posix())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--remote", default=None,
                    help="ssh-адрес, например mastke283@login01.perun.tuke.sk — сверить с кластером")
    args = ap.parse_args()

    # Хеш строится ровно как в env.sh: строки `md5  путь` от `md5sum`, затем md5 от них.
    lines = []
    for path in files():
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        rel = path.relative_to(ROOT).as_posix()
        lines.append("%s  %s" % (digest, rel))
        if args.verbose:
            print("%s  %s" % (digest, rel))

    # Порядок строк байтовый (LC_ALL=C), как на кластере: в других локалях "_"
    # и буквы сортируются иначе, и отпечатки расходятся на ровном месте.
    payload = "".join(line + "\n" for line in sorted(lines)).encode()
    fingerprint = hashlib.md5(payload).hexdigest()[:12]
    print()
    print("файлов: %d" % len(lines))
    print("отпечаток: %s" % fingerprint)

    if args.remote:
        cmd = ("cd ~/dp/projekt && find launcher tools metrics api -name '*.py' "
               "-not -path '*__pycache__*' | LC_ALL=C sort | xargs md5sum "
               "| LC_ALL=C sort | md5sum | cut -c1-12")
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", args.remote, cmd],
                             capture_output=True, text=True, timeout=120)
        remote = res.stdout.strip()
        print("на кластере: %s" % (remote or "не получен"))
        print("СОВПАДАЮТ" if remote == fingerprint else
              "РАСХОДЯТСЯ — кластерные числа получены другим кодом")


if __name__ == "__main__":
    main()
