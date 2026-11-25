"""Filter „nie odpad“ na dvojiciach: zlepší počet odstránených kusov? (08.11.2026)

Body za množstvo rátajú odstránené kusy ako max(0, n_pred − n_po). Falošný nález na „po“
(tieň, list, kameň) ubere poctivému upratovaniu kus. Filter z litter_notlitter_train.py
vyradí kusy s p(nie odpad) ≥ prah na oboch fotografiách. Krížová validácia hovorí, koľko
kusov filter zachytí; tu sa overí, či sa tým počet odstránených kusov po druhoch dvojíc
z results/freeze/verdict/signals_p16full0.json posunie správnym smerom:

  cleaned                     podiel odstránených → 1, falošné nálezy na „po“ → 0
  still_garbage, not_cleaned  podiel odstránených zostane ≈ 0 (filter nesmie vyradiť
                              odpad, ktorý na „po“ ostal)
  partial                     medzi

Kus vlastnej scény posúdi model z tej časti krížovej validácie, ktorá scénu pri učení
nevidela (vlastné kusy sú aj v učiacej vzorke filtra); ostatné kusy model zo všetkých dát.
Kus menší ako 24 px na kratšej strane filter neposudzuje (ostáva).

    python tools/eval_notlitter_pairs.py --out datasets/notlitter_pairs \\
        --own datasets/litter_types_own --taco datasets/litter_notlitter_taco \\
        --taco-litter datasets/litter_notlitter_taco/taco_litter.txt
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
sys.path.insert(0, str(_PROJEKT / "launcher"))

from effnet_crop_data import group_of  # noqa: E402
from litter_notlitter_train import cached_features, fit, fold_of_groups, p_notlitter, training_data  # noqa: E402
from litter_type_own import save_views, views  # noqa: E402

DATASET = _PROJEKT.parent / "Dataset"
SIGNALS = _PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
FAKES = _PROJEKT / "results" / "eval_hybrid" / "fakes_current"


def local(path: str) -> Path:
    """Cesta z klastra → lokálna (ako tools/eval_removed_matching.py)."""
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    return FAKES / Path(path).name

THRESHOLDS = (0.8, 0.9, 0.95)
GOOD_KINDS = ("cleaned",)
STAY_KINDS = ("still_garbage", "not_cleaned_real", "partial", "framed_out", "paintover", "already_clean")


def image_key(path: Path) -> str:
    return path.stem.replace(" ", "_")[:24] + "_" + hashlib.md5(str(path).encode()).hexdigest()[:8]


def harvest(out: Path) -> dict:
    """Detektor na každú fotografiu dvojíc (raz na súbor); pohľady kusov a zoznam kusov."""
    from method_scripts.yolo26_seg.config import get_effective_config
    from method_scripts.yolo26_seg.postprocess import InstancePostprocessor
    from method_scripts.yolo26_seg.viz import iter_instance_masks
    from runners import create_runner

    progress = out / "images.jsonl"
    images = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            images[rec["key"]] = rec
    rows = json.loads(SIGNALS.read_text(encoding="utf-8"))
    todo = {str(local(r[side])) for r in rows for side in ("before", "after")}
    todo = [p for p in sorted(todo) if image_key(Path(p)) not in images]
    if todo:
        runner = create_runner("yolo26_seg")
        model = runner._load_model()
        device = runner._resolve_device()
        class_ids = runner._resolve_class_ids(model)
        cfg = get_effective_config(runner.inference_profile)
        out.mkdir(parents=True, exist_ok=True)
        for n, path in enumerate(todo, 1):
            key = image_key(Path(path))
            image = runner._read_color_image(Path(path))
            try:
                result = runner._run_predict(model, image, device, class_ids, cfg, InstancePostprocessor(cfg))[0]
                masks = list(iter_instance_masks(result, image.shape[:2]))
            finally:
                gc.collect()
            pieces = []
            for i, mask in enumerate(masks):
                v = views(image, mask)
                name = f"{key}__{i + 1:02d}.jpg"
                if v is not None:
                    save_views(out, name, v)
                pieces.append(name if v is not None else None)
            rec = {"key": key, "path": path, "pieces": pieces}
            images[key] = rec
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{n}/{len(todo)} {Path(path).parent.name}/{Path(path).name}: {len(pieces)} kusov", flush=True)
    return images


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--own", type=Path, required=True)
    parser.add_argument("--taco", type=Path, required=True)
    parser.add_argument("--taco-litter", type=Path)
    args = parser.parse_args()

    images = harvest(args.out)
    rows = json.loads(SIGNALS.read_text(encoding="utf-8"))

    # Skupina (scéna) fotografie: vlastná fotografia podľa priečinka, vygenerované „po“ podľa „pred“.
    group = {}
    for r in rows:
        b, a = local(r["before"]), local(r["after"])
        g = f"own:{group_of(str(b))}"
        group.setdefault(image_key(b), g)
        group.setdefault(image_key(a), f"own:{group_of(str(a))}" if DATASET in a.parents else g)

    d = training_data(args.own, args.taco, args.taco_litter)
    fold_of = fold_of_groups(d["groups"])
    fold = np.array([fold_of[g] for g in d["groups"]])
    models = {k: fit(d["X_typed"], d["X"][fold != k], d["y"][fold != k]) for k in range(5)}
    full = fit(d["X_typed"], d["X"], d["y"])

    files = sorted({f for rec in images.values() for f in rec["pieces"] if f})
    X = cached_features(args.out, files)
    row_of = {f: i for i, f in enumerate(files)}
    p = {}
    for key, rec in images.items():
        names = [f for f in rec["pieces"] if f]
        if not names:
            continue
        k = fold_of.get(group.get(key))
        model = models[k] if k is not None else full
        for f, pi in zip(names, p_notlitter(model, X[[row_of[f] for f in names]])):
            p[f] = float(pi)

    def count(key: str, t: float | None) -> int:
        pieces = images[key]["pieces"]
        return len(pieces) if t is None else sum(1 for f in pieces if not (f and p[f] >= t))

    results = []
    for r in rows:
        kb, ka = image_key(local(r["before"])), image_key(local(r["after"]))
        rec = {"id": r["id"], "kind": r["kind"], "group": group[kb]}
        for t in (None, *THRESHOLDS):
            nb, na = count(kb, t), count(ka, t)
            rec[f"t{t}"] = {"n_before": nb, "n_after": na, "removed": max(0, nb - na)}
        results.append(rec)
    (args.out / "pairs.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (args.out / "p_notlitter.json").write_text(json.dumps(p, indent=1), encoding="utf-8")

    by_kind = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
    cols = ["bez filtra", *(f"prah {t}" for t in THRESHOLDS)]
    keys = ["tNone", *(f"t{t}" for t in THRESHOLDS)]
    print("\npodiel odstránených kusov (odstránené / kusy pred), priemer po dvojiciach s kusmi pred")
    print(f"{'druh':<18}{'n':>4}  " + "  ".join(f"{c:>11}" for c in cols))
    for kind, items in sorted(by_kind.items()):
        vals = []
        for k in keys:
            fr = [x[k]["removed"] / x[k]["n_before"] for x in items if x[k]["n_before"]]
            vals.append(f"{statistics.mean(fr):>11.2f}" if fr else f"{'—':>11}")
        print(f"{kind:<18}{len(items):>4}  " + "  ".join(vals))
    print("\nkusy na „po“ (priemer) a dvojice s plným počtom (odstránené = kusy pred)")
    print(f"{'druh':<18}  " + "  ".join(f"{c:>17}" for c in cols))
    for kind, items in sorted(by_kind.items()):
        vals = []
        for k in keys:
            na = statistics.mean(x[k]["n_after"] for x in items)
            full_credit = sum(1 for x in items if x[k]["n_before"] and x[k]["removed"] == x[k]["n_before"])
            vals.append(f"{na:>8.2f} {full_credit:>3}/{len(items):<4}")
        print(f"{kind:<18}  " + "  ".join(vals))
    print("výsledky:", args.out / "pairs.json")


if __name__ == "__main__":
    main()
