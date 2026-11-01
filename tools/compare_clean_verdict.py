"""P32: porovnanie čistého prepočtu signálov hybridu s pôvodnými cache, záznam po zázname.

Rozdiel v signáloch, ktoré závisia od masky detektora (`fov_coverage`, úbytok plochy),
pri inak rovnakých vstupoch znamená, že pôvodný záznam čítal masku iného modelu
(súbežné behy, spoločný priečinok artefaktov). Vypíše počet zmenených záznamov, zmenené
rozhodnutia a vyváženú presnosť na populácii z fotografií pred a po.

    python tools/compare_clean_verdict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from launcher.hybrid_fusion import fuse  # noqa: E402
from hybrid_population import photo_population  # noqa: E402
import compare_verdicts as cv  # noqa: E402

NEW = _PROJEKT / "results" / "p32"
OLD_FREEZE = _PROJEKT / "results" / "freeze" / "verdict"
OLD_CACHE = _PROJEKT / "results" / "cluster_backup" / "results" / "signals_cache"
OLD_CV = _PROJEKT / "results" / "signals_cv"

FULL = {"p4mix0": OLD_FREEZE / "signals_p4mix0_fo2.json",
        "p16full0": OLD_CACHE / "signals_p16full0_fo2.json",
        "orig": OLD_FREEZE / "signals_orig_oldfilters.json"}
CV_SETS = {"p25cv": "signals_p25cv_fold", "p28cv16": "signals_p28cv16_fold", "p29ocv": "signals_p29ocv_fold"}


def records(path: Path, fold_only: bool) -> dict[str, dict]:
    out = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        if fold_only and "copied_from" in r:
            continue
        if r.get("signals") and not r.get("error"):
            out[r["id"]] = r
    return out


def compare(label: str, old: dict, new: dict) -> None:
    ids = sorted(set(old) & set(new))
    changed, flips = [], []
    for i in ids:
        a, b = old[i]["signals"], new[i]["signals"]
        diff = [k for k in set(a) | set(b)
                if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float))
                and abs(float(a[k]) - float(b[k])) > 1e-3]
        if diff:
            changed.append((i, sorted(diff)))
        if (fuse(a).verdict == "cleaned") != (fuse(b).verdict == "cleaned"):
            flips.append(i)
    pop_old, _, _ = photo_population([old[i] for i in ids])
    pop_new, _, _ = photo_population([new[i] for i in ids])
    po = {r["id"]: fuse(r["signals"]).verdict == "cleaned" for r in pop_old}
    pn = {r["id"]: fuse(r["signals"]).verdict == "cleaned" for r in pop_new}
    lab = {r["id"]: r["label"] for r in pop_new}
    common = sorted(set(po) & set(pn))
    bo = cv.balanced_accuracy(po, lab, common)[2]
    bn = cv.balanced_accuracy(pn, lab, common)[2]
    print(f"{label:22s} záznamov {len(ids):3d} | zmenené signály {len(changed):3d} | zmenené rozhodnutia "
          f"{len(flips):2d} {flips[:6]} | vyvážená {bo:.3f} -> {bn:.3f} (n = {len(common)})")
    for i, keys in changed[:5]:
        print(f"    {i}: {', '.join(keys[:6])}")


def main() -> None:
    for name, old_path in FULL.items():
        new_path = NEW / f"signals_p32_{name}.json"
        if new_path.exists() and old_path.exists():
            compare(name, records(old_path, False), records(new_path, False))
    for name, prefix in CV_SETS.items():
        old, new = {}, {}
        for k in range(5):
            o, n = OLD_CV / f"{prefix}{k}.json", NEW / f"signals_p32_{name}_fold{k}.json"
            if o.exists() and n.exists():
                old.update(records(o, True))
                new.update(records(n, True))
        if new:
            compare(name, old, new)


if __name__ == "__main__":
    main()
