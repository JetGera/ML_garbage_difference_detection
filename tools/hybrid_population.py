"""Populácia párov, na ktorej sa hodnotí verdikt hybridu — definovaná na jednom mieste.

Ladenie (`eval_hybrid.py search/tune`), ablácia, McNemar (`compare_verdicts.py`) aj
konformná kontrola (`conformal_review.py`) musia počítať na tej istej množine, inak ich
čísla nie sú porovnateľné. Zoznam negatív bol doteraz prepísaný v každom súbore zvlášť.

Z populácie vypadávajú štyri druhy párov, každý z iného dôvodu:

  self       before↔before; úbytok je nulový analyticky (NEG_KINDS ich neobsahuje)
  duplikát   `clean_extra_<N>`, keď scénu už pokrýva `clean_<N>` (drop_mirrored_extras)
  zhodné     „po“ je bajtovo tá istá snímka ako „pred“ — self-pár pod iným menom
  generované „po“ vyrobil generatívny model zo snímky „pred“; má v dátach obe značky,
             pre protipodvodovú vrstvu je to podvrh vždy → hodnotí sa zvlášť ako útok

Posledné dva sa určujú meraním obrázkov (`tools/find_derived_afters.py`), výsledok je
v `results/conformal/derived_afters.json`. Bez neho nástroje počítajú na surovej sade
a povedia to.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# Bez self-párov (before↔before): úbytok je na nich nulový analyticky, takže by
# špecificitu len nafúkli (0.966 namiesto 0.935 pri tom istom modeli).
NEG_KINDS = ("still_garbage", "partial", "paintover", "already_clean",
             "not_cleaned_real", "framed_out", "not_same_scene")

DERIVED = Path(__file__).resolve().parents[1] / "results" / "conformal" / "derived_afters.json"

_EXTRA_PREFIX = "clean_extra_"


def drop_mirrored_extras(records: Iterable[dict]) -> List[dict]:
    """Vyhodí `clean_extra_<N>`, ak tú istú scénu už pokrýva `clean_<N>`.

    `eval_hybrid._extra_positive_pairs` berie páry z koreňa Dataset/ (52+), lebo kedysi
    nemali masku a `discover_pairs` ich nevidel. Scéna 67 masku medzičasom dostala,
    takže sa v cache ocitla dvakrát — `clean_67` aj `clean_extra_67` sú bajt po bajte
    tá istá snímka pred aj po (overené md5, 24.09.2026). Do recallu sa rátala dvakrát.

    Zdroj je opravený (extra páry preskakujú scény s maskou), ale cache nazbierané
    predtým duplikát obsahujú — preto sa filtruje aj pri čítaní.
    """
    records = list(records)
    ids = {r["id"] for r in records}
    return [r for r in records
            if not (r["id"].startswith(_EXTRA_PREFIX)
                    and "clean_" + r["id"][len(_EXTRA_PREFIX):] in ids)]


def load_derived(path: Path = DERIVED) -> Dict[str, dict]:
    """{id: {"class": identical|derived|named_ai|photo|missing, "generated": bool, ...}}."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def excluded_ids(derived: Dict[str, dict]) -> Tuple[set, set]:
    """(zhodné s „pred“, generované) — id párov, ktoré do populácie nepatria."""
    identical = {k for k, v in derived.items() if v.get("class") == "identical"}
    generated = {k for k, v in derived.items() if v.get("generated")}
    return identical, generated


def photo_population(records: Iterable[dict],
                     derived: Dict[str, dict] | None = None) -> Tuple[List[dict], List[dict], str]:
    """(páry z fotografií, generované páry, jednoriadkový popis toho, čo vypadlo).

    Duplikáty sa vyhadzujú vždy. Zhodné a generované len vtedy, keď je k dispozícii
    meranie — inak sa vráti surová sada a popis na to upozorní.
    """
    records = drop_mirrored_extras(records)
    derived = load_derived() if derived is None else derived
    if not derived:
        return records, [], "POZOR: bez derived_afters.json — surová sada vrátane generovaných „po“"
    identical, generated = excluded_ids(derived)
    kept = [r for r in records if r["id"] not in identical and r["id"] not in generated]
    attacks = [r for r in records if r["id"] in generated]
    dropped = len(records) - len(kept) - len(attacks)
    note = (f"vyradené: {dropped} s „po“ zhodným s „pred“, {len(attacks)} generovaných "
            f"(hodnotia sa zvlášť ako útok)")
    return kept, attacks, note
