"""Klasifikátor typu kusu odpadu: SigLIP2 SO400M, tri pohľady na kus, TACO + vlastné kusy (02.11.2026).

Skupiny: drobny, bezny, velky a nemusor (falošný nález detektora). TACO nemá nemusor ani kopy,
tie prinášajú vlastné kusy z litter_type_own.py s ručným označením (labels_litter.txt pre kusy
na maske, labels_after.txt pre nálezy na fotografiách po upratovaní; kusy mimo masky sú nemusor).

Vlastné kusy sa hodnotia krížovou validáciou po skupinách scén: v každom kroku sa model učí na
celom TACO a na vlastných kusoch zo 4/5 scén a testuje na zvyšných. Porovnáva sa s modelom
naučeným iba na TACO.

    python tools/litter_type_train.py --own datasets/litter_types_own [--save weights/litter_type_siglip2.joblib]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT / "tools"))

VIEWS = ("tight", "masked", "context")
MODEL = ("ViT-SO400M-14-SigLIP2", "webli")
LABELS = ["drobny", "bezny", "velky", "nemusor"]
CODE = {"d": "drobny", "b": "bezny", "v": "velky", "n": "nemusor"}


def embed(folder: Path, files: list[str]) -> np.ndarray:
    import open_clip
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL[0], pretrained=MODEL[1], device=device)
    model.eval()
    out = []
    for view in VIEWS:
        feats = []
        for start in range(0, len(files), 32):
            batch = []
            for name in files[start:start + 32]:
                with Image.open(folder / view / name) as raw:
                    batch.append(preprocess(raw.convert("RGB")))
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                f = model.encode_image(torch.stack(batch).to(device)).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        out.append(np.concatenate(feats))
    return np.concatenate(out, axis=1)


def own_rows(own: Path):
    rows = json.loads((own / "index.json").read_text(encoding="utf-8"))
    mapping = json.loads((own / "grids" / "mapping.json").read_text(encoding="utf-8"))
    by_file = {}
    for prefix, name in (("L", "labels_litter.txt"), ("A", "labels_after.txt")):
        for line in (own / name).read_text(encoding="utf-8").split("\n"):
            if line.strip():
                key, code = line.split()
                by_file[mapping[prefix][key[1:]]] = code
    out = []
    for r in rows:
        code = by_file.get(r["file"], "n" if r["label"] == "nemusor" and r["side"] == "before" else None)
        if code in CODE:
            out.append({**r, "group_label": CODE[code]})
    return out


def report(title, truth, pred, prob_tiny=None):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix

    labels = [l for l in LABELS if l in set(truth) | set(pred)]
    print(f"\n{title}: vyvážená presnosť {balanced_accuracy_score(truth, pred):.3f}")
    print("riadky = skutočnosť, stĺpce = odhad:", labels)
    for label, row in zip(labels, confusion_matrix(truth, pred, labels=labels)):
        print(f"  {label:8s} {row}  záchyt {row[labels.index(label)] / max(row.sum(), 1):.2f}")
    if prob_tiny is not None:
        is_tiny = np.asarray(truth) == "drobny"
        for thr in (0.7, 0.85):
            sel = prob_tiny >= thr
            print(f"  drobný p≥{thr}: presnosť {(sel & is_tiny).sum() / max(sel.sum(), 1):.3f}, záchyt {(sel & is_tiny).sum() / is_tiny.sum():.3f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from sklearn.linear_model import LogisticRegression

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--own", type=Path, required=True)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--no-nemusor", action="store_true", help="bez skupiny nemusor (len typ odpadu)")
    args = parser.parse_args()

    taco_dir = _PROJEKT / "datasets/litter_types/views"
    taco_rows = json.loads((taco_dir / "index.json").read_text(encoding="utf-8"))
    taco = np.load(taco_dir / "feat_siglip2_so400m.npz")
    Xt = np.concatenate([taco[v] for v in VIEWS], axis=1)
    yt = np.array([r["group"] for r in taco_rows])

    rows = own_rows(args.own)
    cache = args.own / "feat_siglip2_so400m.npy"
    files = [r["file"] for r in rows]
    if cache.exists() and json.loads((args.own / "feat_files.json").read_text()) == files:
        Xo = np.load(cache)
    else:
        Xo = embed(args.own, files)
        np.save(cache, Xo)
        (args.own / "feat_files.json").write_text(json.dumps(files))
    yo = np.array([r["group_label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    if args.no_nemusor:
        keep = yo != "nemusor"
        Xo, yo, groups = Xo[keep], yo[keep], groups[keep]
    print("vlastné kusy:", dict(zip(*np.unique(yo, return_counts=True))), "scén:", len(set(groups)))

    def fit(X, y):
        return LogisticRegression(max_iter=5000, class_weight="balanced", C=2.0).fit(X, y)

    # Iba TACO: nepozná „nemusor“, takže na vlastných kusoch sa hodnotí len odpad.
    litter = yo != "nemusor"
    m = fit(Xt, yt)
    p = m.predict_proba(Xo[litter])
    report("iba TACO, vlastné kusy odpadu", yo[litter], m.predict(Xo[litter]), p[:, list(m.classes_).index("drobny")])

    # TACO + vlastné, krížová validácia po scénach.
    rng = np.random.default_rng(0)
    scene_ids = np.array(sorted(set(groups)))
    rng.shuffle(scene_ids)
    folds = {g: i % 5 for i, g in enumerate(scene_ids)}
    fold = np.array([folds[g] for g in groups])
    pred = np.empty(len(yo), dtype=object)
    tiny = np.zeros(len(yo))
    for k in range(5):
        test = fold == k
        m = fit(np.concatenate([Xt, Xo[~test]]), np.concatenate([yt, yo[~test]]))
        pred[test] = m.predict(Xo[test])
        tiny[test] = m.predict_proba(Xo[test])[:, list(m.classes_).index("drobny")]
    report("TACO + vlastné (CV po scénach), všetky kusy", list(yo), list(pred), tiny)
    report("TACO + vlastné (CV po scénach), len odpad", list(yo[litter]), list(pred[litter]), tiny[litter])

    if args.save:
        import joblib

        final = fit(np.concatenate([Xt, Xo]), np.concatenate([yt, yo]))
        joblib.dump({"probe": final, "labels": list(final.classes_), "clip": f"{MODEL[0]}/{MODEL[1]}", "views": VIEWS}, args.save)
        print("uložené:", args.save)


if __name__ == "__main__":
    main()
