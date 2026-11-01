"""Rozdelenie scén do foldov pre krížovú validáciu detektora (P19).

`eval_cv.py` nie je krížová validácia: jeden hotový checkpoint prejde všetky páry a 45
z 55 pochádza zo scén, na ktorých sa model učil (hpc_todo.md, P19). Tu sa scény s ručnou
maskou rozdelia do K foldov tak, aby sa pre každý fold dal postaviť tréningový set BEZ
jeho scén (`build_custom_yolo_dataset.py --exclude-dirs`) a model sa hodnotil len na nich.

Skupina = číslo scény z mena priečinka, takže `25 bad` a `25 easy` idú spolu (rovnako
ako v `hybrid_population` / `conformal_review`); páry `43` a `43#2` sú v jednom priečinku.
Priradenie je deterministické: skupiny zoradené podľa md5 a rozdané po kole, aby foldy
mali podobný počet scén.

    python tools/scene_folds.py --src ../Dataset/!masks_for_training --folds 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
OUT = _PROJEKT / "results" / "cv" / "folds.json"
_NUMBER = re.compile(r"^(\d+)")


def has_mask(folder: Path) -> bool:
    return any(p.is_file() and "mask" in p.name.lower() for p in folder.iterdir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=_PROJEKT.parent / "Dataset" / "!masks_for_training")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    groups: dict[str, list[str]] = defaultdict(list)
    for folder in sorted(p for p in args.src.iterdir() if p.is_dir() and has_mask(p)):
        match = _NUMBER.match(folder.name)
        groups[match.group(1) if match else folder.name].append(folder.name)

    ordered = sorted(groups, key=lambda g: hashlib.md5(g.encode("utf-8")).hexdigest())
    folds = [{"fold": k, "groups": [], "folders": []} for k in range(args.folds)]
    for index, group in enumerate(ordered):
        fold = folds[index % args.folds]
        fold["groups"].append(group)
        fold["folders"].extend(groups[group])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"source": str(args.src), "folds": folds}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"skupín so scénami s maskou: {len(groups)}, priečinkov: {sum(len(v) for v in groups.values())}")
    for fold in folds:
        print(f"  fold {fold['fold']}: {len(fold['groups'])} skupín, priečinky {', '.join(fold['folders'])}")
    print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
