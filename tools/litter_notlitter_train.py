"""Filter „odpad / nie odpad“ nad kusmi detektora: SigLIP2 SO400M, tri pohľady (08.11.2026).

Štvrtá skupina „nemusor“ v klasifikátore typu (litter_type_train.py) mala len 53 vlastných
príkladov. Tu je samostatný binárny filter s väčšou vzorkou falošných nálezov:

  odpad      výrezy TACO podľa obrysov (datasets/litter_types/views), kusy z TACO aspoň
             z polovice na obryse a vlastné kusy na ručnej maske (drobny/bezny/velky);
  nie odpad  nálezy detektora na TACO mimo obrysov (litter_notlitter_taco.py) bez tých,
             ktoré človek pri prezretí označil za odpad (--taco-litter), a vlastné falošné
             nálezy (pred mimo masky, po s označením n).

Filter sa smie použiť, len ak takmer nevyradí skutočný odpad. Rozhoduje krížová validácia
po skupinách (vlastné kusy po scénach, kusy TACO po fotografiách): pre každý prah sa vypíše,
aký podiel vlastného odpadu filter označí „nie odpad“ (cieľ < 2 %) a koľko falošných
nálezov zachytí.

    python tools/litter_notlitter_train.py --own datasets/litter_types_own \
        --taco datasets/litter_notlitter_taco [--taco-litter <zoznam.txt>] [--save <súbor.joblib>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT / "tools"))

from litter_type_train import MODEL, VIEWS, embed, own_rows  # noqa: E402

THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)


def cached_features(folder: Path, files: list[str]) -> np.ndarray:
    cache, names = folder / "feat_siglip2_so400m.npy", folder / "feat_files.json"
    if cache.exists() and names.exists() and json.loads(names.read_text()) == files:
        return np.load(cache)
    X = embed(folder, files)
    np.save(cache, X)
    names.write_text(json.dumps(files))
    return X


def training_data(own_dir: Path, taco_dir: Path, taco_litter: Path | None) -> dict:
    """Vlastnosti a označenia: vlastné kusy, nálezy TACO a výrezy TACO (len odpad, mimo CV)."""
    # Výrezy TACO podľa obrysov: len odpad, pomocná vzorka (nehodnotí sa).
    views = _PROJEKT / "datasets/litter_types/views"
    taco_typed = np.load(views / "feat_siglip2_so400m.npz")
    X_typed = np.concatenate([taco_typed[v] for v in VIEWS], axis=1)

    own = own_rows(own_dir)
    X_own = cached_features(own_dir, [r["file"] for r in own])
    y_own = np.array([r["group_label"] == "nemusor" for r in own])
    g_own = np.array([f"own:{r['group']}" for r in own])

    rejected = set()
    if taco_litter and taco_litter.exists():
        rejected = {line.strip() for line in taco_litter.read_text(encoding="utf-8").split("\n") if line.strip()}
    # Vlastnosti sa počítajú pre všetky nálezy, aby sa po prezretí nemuseli počítať znova.
    harvest = json.loads((taco_dir / "index.json").read_text(encoding="utf-8"))
    X_h = cached_features(taco_dir, [r["file"] for r in harvest])
    keep = np.array([not (r["label"] == "nemusor" and r["file"] in rejected) for r in harvest])
    harvest = [r for r, k in zip(harvest, keep) if k]
    X_h = X_h[keep]
    y_h = np.array([r["label"] == "nemusor" for r in harvest])
    g_h = np.array([r["group"] for r in harvest])
    return {"own": own, "harvest": harvest, "rejected": rejected, "X_typed": X_typed,
            "X": np.concatenate([X_own, X_h]), "y": np.concatenate([y_own, y_h]),
            "groups": np.concatenate([g_own, g_h]), "n_own": len(y_own)}


def fit(X_typed: np.ndarray, Xf: np.ndarray, yf: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    Xa = np.concatenate([X_typed, Xf])
    ya = np.concatenate([np.zeros(len(X_typed), bool), yf])
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=2.0).fit(Xa, ya)


def fold_of_groups(groups: np.ndarray, k: int = 5) -> dict:
    """Pevné rozdelenie skupín (scén, fotografií TACO) do k častí krížovej validácie."""
    rng = np.random.default_rng(0)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    return {g: i % k for i, g in enumerate(uniq)}


def p_notlitter(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(True)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--own", type=Path, required=True)
    parser.add_argument("--taco", type=Path, required=True)
    parser.add_argument("--taco-litter", type=Path, help="súbory TACO „nemusor“, ktoré sú pri prezretí odpad")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--dump", type=Path, help="JSON s CV pravdepodobnosťou pre každý nález TACO")
    parser.add_argument("--threshold", type=float, default=0.9, help="prah p(nie odpad) uložený s modelom")
    args = parser.parse_args()

    d = training_data(args.own, args.taco, args.taco_litter)
    own, harvest, X, y, groups, X_typed = d["own"], d["harvest"], d["X"], d["y"], d["groups"], d["X_typed"]
    is_own = np.arange(len(y)) < d["n_own"]
    print(f"vlastné: odpad {int((~y[is_own]).sum())}, nie odpad {int(y[is_own].sum())}, scén {len(set(groups[is_own]))}")
    print(f"TACO nálezy: odpad {int((~y[~is_own]).sum())}, nie odpad {int(y[~is_own].sum())} "
          f"(vyradených pri prezretí {len(d['rejected'])})")

    fold_of = fold_of_groups(groups)
    fold = np.array([fold_of[g] for g in groups])
    p = np.zeros(len(y))
    for k in range(5):
        test = fold == k
        p[test] = p_notlitter(fit(X_typed, X[~test], y[~test]), X[test])

    for name, sel in (("vlastné scény", is_own), ("TACO nálezy", ~is_own)):
        print(f"\n{name} (CV po skupinách): odpad {int((~y[sel]).sum())}, nie odpad {int(y[sel].sum())}")
        print("  prah  odpad vyradený  nie odpad zachytený")
        for t in THRESHOLDS:
            flag = p[sel] >= t
            lost = (flag & ~y[sel]).sum() / max((~y[sel]).sum(), 1)
            caught = (flag & y[sel]).sum() / max(y[sel].sum(), 1)
            print(f"  {t:.2f}  {lost:14.3f}  {caught:19.3f}")
    if is_own.any():
        worst = np.argsort(-np.where(~y & is_own, p, -1))[:8]
        print("\nvlastný odpad s najvyšším p(nie odpad):",
              ", ".join(f"{own[i]['file']} {p[i]:.2f}" for i in worst if ~y[i] and is_own[i]))

    if args.dump:
        # Pravdepodobnosti z CV pre nálezy TACO: „nie odpad“ s nízkym p sú kandidáti na prezretie
        # (obrysy TACO nie sú úplné, časť z nich je neobkreslený odpad).
        rows = [{**r, "p_notlitter": round(float(pi), 4)} for r, pi in zip(harvest, p[~is_own])]
        args.dump.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print("CV pravdepodobnosti:", args.dump)

    if args.save:
        import joblib

        final = fit(X_typed, X, y)
        joblib.dump({"probe": final, "clip": f"{MODEL[0]}/{MODEL[1]}", "views": VIEWS,
                     "threshold": args.threshold}, args.save)
        print("uložené:", args.save)


if __name__ == "__main__":
    main()
