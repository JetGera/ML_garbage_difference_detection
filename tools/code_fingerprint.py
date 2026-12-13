"""Odtlačok kódovej základne — ten istý hash, aký vypisuje jobs/env.sh na klastri.

Kontrola jedným príkazom odpovedá na otázku «klaster počíta tým istým kódom ako ja?».
Rozdiel tu znamená, že klastrové čísla vznikli iným kódom a s lokálnymi
sú neporovnateľné — presne tá chyba, kvôli ktorej sa hodnotilo na 52 pároch z 55.

    python tools/code_fingerprint.py
        python tools/code_fingerprint.py --verbose    # s rozpisom po súboroch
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
                    help="ssh adresa, napr. mastke283@login01.perun.tuke.sk — porovnať s klastrom")
    args = ap.parse_args()

    # Hash sa zostavuje presne ako v env.sh: riadky `md5  cesta` z `md5sum`, potom md5 z nich.
    lines = []
    for path in files():
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        rel = path.relative_to(ROOT).as_posix()
        lines.append("%s  %s" % (digest, rel))
        if args.verbose:
            print("%s  %s" % (digest, rel))

    # Poradie riadkov je bajtové (LC_ALL=C), ako na klastri: v iných lokalitách sa "_"
    # a písmená radia inak a odtlačky sa rozchádzajú na rovnom mieste.
    payload = "".join(line + "\n" for line in sorted(lines)).encode()
    fingerprint = hashlib.md5(payload).hexdigest()[:12]
    print()
    print("súborov: %d" % len(lines))
    print("odtlačok: %s" % fingerprint)

    if args.remote:
        cmd = ("cd ~/dp/projekt && find launcher tools metrics api -name '*.py' "
               "-not -path '*__pycache__*' | LC_ALL=C sort | xargs md5sum "
               "| LC_ALL=C sort | md5sum | cut -c1-12")
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", args.remote, cmd],
                             capture_output=True, text=True, timeout=120)
        remote = res.stdout.strip()
        print("na klastri: %s" % (remote or "nezískaný"))
        print("ZHODUJÚ SA" if remote == fingerprint else
              "ROZCHÁDZAJÚ SA — klastrové čísla vznikli iným kódom")


if __name__ == "__main__":
    main()
