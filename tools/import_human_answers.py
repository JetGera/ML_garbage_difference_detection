"""Zlúči odpovede hodnotiteľov bez účtu do stromu results/human_baseline/db_v2 (verzia 2) alebo archive_v1/db (verzia 1).

Hodnotiteľ bez prihlásenia ukladá odpovede v prehliadači a pošle autorovi súbor
(tlačidlo „Uložiť súbor s odpoveďami“) alebo skopírovaný text JSON. Tento nástroj ich
zapíše do rovnakého tvaru ako odpovede prihlásených (answers/<id>/items/<kľúč>.json),
takže ich `tools/eval_human_baseline.py --db-dir` načíta spolu.

Ten istý hodnotiteľ môže poslať viac súborov (priebežne a na konci): odpoveď ku kľúču
sa prepíše len novšou (pole `at`). Odpovede s neznámym kľúčom alebo neplatnou hodnotou
sa vynechajú a vypíšu.

    python tools/import_human_answers.py odpovede/*.json
    python tools/import_human_answers.py --dry-run upratane-odpovede-jana.json

Druhá verzia stránky (09.11.2026, „Overenie upratania“) posiela CSV (oddeľovač ;) a má jednu otázku s pevným pravidlom:
`real` = yes/no a nepovinný dôvod `reason` (place / litter / edited / frame). Súbory s
`version: 2` sa bez `--db-dir` zapíšu do results/human_baseline/db_v2, aby sa odpovede dvoch
rôznych otázok nezmiešali.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
# Odpovede prvej verzie stránky sú od 09.11.2026 v archíve (autor ich nahradí prechodom verzie 2).
DB = _PROJEKT / "results" / "human_baseline" / "archive_v1" / "db"
DB_V2 = _PROJEKT / "results" / "human_baseline" / "db_v2"
KEY = _PROJEKT / "results" / "human_baseline" / "key.json"
VALUES = {
    "same": {"yes", "no"},
    "left": {"none", "little", "much"},
    "edited": {"yes", "no", "unsure"},
    "award": {"yes", "no"},
}
VALUES_V2 = {"real": {"yes", "no"}, "reason": {None, "place", "litter", "edited", "frame"}}
LABELER = re.compile(r"^local-[a-z0-9]{4,16}$")


CSV_HEADER = "labeler;name;key;real;reason;ms;position;revised;at"


def read_csv_export(text: str) -> dict:
    """CSV verzie 2 (súbor zo stránky alebo text vložený do e-mailu) → rovnaký tvar ako JSON."""
    import csv
    import io

    lines = text[text.index(CSV_HEADER):].splitlines()
    answers, labeler, name = {}, "", ""
    for row in csv.DictReader(io.StringIO("\n".join(lines)), delimiter=";"):
        if not row.get("key"):
            continue
        labeler, name = row["labeler"], row["name"]
        number = lambda field: int(row[field]) if (row.get(field) or "").strip().lstrip("-").isdigit() else None  # noqa: E731
        answers[row["key"]] = {"v": 2, "key": row["key"], "real": row["real"], "reason": row["reason"] or None,
                               "ms": number("ms"), "position": number("position"),
                               "revised": number("revised"), "at": number("at")}
    return {"version": 2, "labeler": labeler, "name": name, "mode": "local", "answers": answers}


def read_export(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig").strip()
    if CSV_HEADER in text:
        return read_csv_export(text)
    # Skopírovaný text môže byť vložený do e-mailu s okolitým textom: berie sa prvý objekt JSON.
    start = text.find("{")
    body, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        raise ValueError("chýba pole answers")
    return body


def valid(answer: dict, version: int = 1) -> bool:
    values = VALUES_V2 if version == 2 else VALUES
    return isinstance(answer, dict) and all(answer.get(f) in allowed for f, allowed in values.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--db-dir", type=Path, help="predvolene db (verzia 1) alebo db_v2 (verzia 2)")
    parser.add_argument("--dry-run", action="store_true", help="iba vypísať, nič nezapisovať")
    args = parser.parse_args()

    known = set(json.loads(KEY.read_text(encoding="utf-8")).values())
    for path in args.files:
        try:
            body = read_export(path)
        except (OSError, ValueError) as exc:
            print(f"{path}: preskočené ({exc})", file=sys.stderr)
            continue
        labeler = str(body.get("labeler") or "")
        if body.get("mode") == "shared" or not LABELER.match(labeler):
            # Prihlásení majú odpovede už v databáze stránky; id iného tvaru nie je zo stránky.
            print(f"{path}: preskočené (hodnotiteľ {labeler!r} nie je z režimu bez účtu)", file=sys.stderr)
            continue
        version = 2 if body.get("version") == 2 else 1
        db_dir = args.db_dir or (DB_V2 if version == 2 else DB)
        items = db_dir / "answers" / labeler / "items"
        written, kept, rejected = 0, 0, []
        for key, answer in body["answers"].items():
            if key not in known or not valid(answer, version) or answer.get("key", key) != key:
                rejected.append(key)
                continue
            target = items / f"{key}.json"
            if target.exists():
                old = json.loads(target.read_text(encoding="utf-8"))
                if (old.get("at") or 0) >= (answer.get("at") or 0):
                    kept += 1
                    continue
            written += 1
            if not args.dry_run:
                items.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({**answer, "key": key}, indent=2, ensure_ascii=False), encoding="utf-8")
        if not args.dry_run:
            meta = db_dir / "answers" / f"{labeler}.json"
            meta.write_text(json.dumps({
                "name": body.get("name") or "",
                "answered": len(list(items.glob("*.json"))) if items.exists() else 0,
                "total": body.get("total"),
                "exportedAt": body.get("exportedAt"),
                "source": path.name,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
        name = body.get("name") or "bez mena"
        print(f"{path.name}: verzia {version}, {labeler} ({name}) — nových/novších {written}, ponechaných {kept}, vynechaných {len(rejected)}")
        if rejected:
            print(f"  vynechané kľúče: {', '.join(rejected[:10])}{' …' if len(rejected) > 10 else ''}")


if __name__ == "__main__":
    main()
