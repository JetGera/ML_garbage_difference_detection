"""Typ kusu odpadu podľa veľkosti v skutočnosti: drobný, bežný, veľký (01.11.2026).

Detektor má jedinú triedu „odpad“ a body za kus odpadu dnes rátajú len s podielom záberu,
ktorý závisí od vzdialenosti fotoaparátu. Ohorok odfotený zblízka tak váži ako vrece.
Tu sa overuje, či sa typ kusu dá určiť z jeho výrezu pomocou CLIP (ViT-B-32, ten istý
model, ktorý služba používa ako bránu relevantnosti):

  zero-shot   porovnanie výrezu s textovými opismi skupín, bez učenia;
  probe       logistická regresia nad vlastnosťami CLIP, naučená na výrezoch TACO.

Dáta: TACO (CC BY 4.0), 60 typov zlúčených do troch skupín (GROUPS). Rozdelenie na učiace
a testovacie výrezy je podľa fotografie, aby výrezy z jednej snímky neboli v oboch častiach.

    python tools/litter_type.py crops --out <priečinok>
    python tools/litter_type.py eval --crops <priečinok> [--save-probe <súbor.joblib>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_PROJEKT = Path(__file__).resolve().parents[1]
TACO = _PROJEKT / "datasets" / "TACO" / "data"

GROUPS = {
    "drobny": [
        "Cigarette", "Plastic bottle cap", "Metal bottle cap", "Pop tab", "Plastic straw", "Paper straw",
        "Broken glass", "Other plastic wrapper", "Plastic utensils", "Tissues", "Aluminium foil",
        "Other plastic", "Scrap metal", "Rope & strings",
    ],
    "bezny": [
        "Clear plastic bottle", "Glass bottle", "Other plastic bottle", "Drink can", "Food Can",
        "Disposable plastic cup", "Paper cup", "Foam cup", "Glass cup", "Other plastic cup",
        "Other carton", "Drink carton", "Meal carton", "Egg carton", "Toilet tube", "Normal paper",
        "Magazine paper", "Wrapping paper", "Crisp packet", "Plastic lid", "Metal lid",
        "Disposable food container", "Foam food container", "Spread tub", "Other plastic container",
        "Styrofoam piece", "Squeezable tube", "Shoe", "Glass jar", "Plastic film", "Single-use carrier bag",
        "Paper bag", "Six pack rings", "Aluminium blister pack", "Carded blister pack", "Plastic glooves",
        "Aerosol",
    ],
    "velky": ["Garbage bag", "Corrugated carton", "Pizza box", "Polypropylene bag", "Tupperware"],
}
NAME_TO_GROUP = {name: group for group, names in GROUPS.items() for name in names}
PROMPTS = {
    "drobny": [
        "a photo of a cigarette butt on the ground",
        "a photo of a bottle cap on the ground",
        "a photo of a small candy wrapper on the ground",
        "a photo of a small piece of litter",
    ],
    "bezny": [
        "a photo of a plastic bottle on the ground",
        "a photo of a drink can on the ground",
        "a photo of a disposable cup on the ground",
        "a photo of a food carton on the ground",
    ],
    "velky": [
        "a photo of a full garbage bag",
        "a photo of a large cardboard box",
        "a photo of a big bag of trash",
        "a photo of bulky waste",
    ],
}
MARGIN = 0.15
MIN_SIDE = 24


def is_test(image_name: str) -> bool:
    return int(hashlib.sha1(image_name.encode()).hexdigest(), 16) % 5 == 0


def cmd_crops(out: Path) -> None:
    data = json.loads((TACO / "annotations.json").read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"]}
    by_image: dict[int, list] = {}
    for ann in data["annotations"]:
        if categories[ann["category_id"]] in NAME_TO_GROUP:
            by_image.setdefault(ann["image_id"], []).append(ann)
    rows = []
    for image_id, anns in by_image.items():
        info = images[image_id]
        with Image.open(TACO / info["file_name"]) as raw:
            # Rámčeky TACO sú v súradniciach otočenej snímky (EXIF orientácia).
            image = ImageOps.exif_transpose(raw).convert("RGB")
        split = "test" if is_test(info["file_name"]) else "train"
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if min(w, h) < MIN_SIDE:
                continue
            mx, my = w * MARGIN, h * MARGIN
            box = (max(0, x - mx), max(0, y - my), min(image.width, x + w + mx), min(image.height, y + h + my))
            if box[2] - box[0] < MIN_SIDE or box[3] - box[1] < MIN_SIDE:
                continue
            crop = image.crop(tuple(int(v) for v in box))
            crop.thumbnail((448, 448))
            group = NAME_TO_GROUP[categories[ann["category_id"]]]
            name = f"{split}/{group}/{ann['id']}.jpg"
            (out / split / group).mkdir(parents=True, exist_ok=True)
            crop.save(out / name, quality=90)
            rows.append({"file": name, "group": group, "split": split, "type": categories[ann["category_id"]]})
    (out / "index.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(Counter((r["split"], r["group"]) for r in rows))


def clip_model():
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai", device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer("ViT-B-32-quickgelu"), device


def embed_images(paths, model, preprocess, device, batch=64):
    import torch

    feats = []
    for start in range(0, len(paths), batch):
        tensors = []
        for path in paths[start:start + batch]:
            with Image.open(path) as raw:
                tensors.append(preprocess(raw.convert("RGB")))
        with torch.no_grad():
            f = model.encode_image(torch.stack(tensors).to(device)).float()
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(feats)


def report(title, truth, predicted, labels):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix

    print(f"\n{title}: vyvážená presnosť {balanced_accuracy_score(truth, predicted):.3f}")
    matrix = confusion_matrix(truth, predicted, labels=labels)
    print("riadky = skutočnosť, stĺpce = odhad:", labels)
    for label, row in zip(labels, matrix):
        print(f"  {label:7s} {row}  recall {row[labels.index(label)] / max(row.sum(), 1):.3f}")


def cmd_eval(crops: Path, save_probe: Path | None) -> None:
    import torch
    from sklearn.linear_model import LogisticRegression

    rows = json.loads((crops / "index.json").read_text(encoding="utf-8"))
    labels = list(GROUPS)
    model, preprocess, tokenizer, device = clip_model()
    feats = embed_images([crops / r["file"] for r in rows], model, preprocess, device)
    groups = np.array([r["group"] for r in rows])
    test = np.array([r["split"] == "test" for r in rows])

    # Zero-shot: priemer textových vlastností opisov každej skupiny.
    with torch.no_grad():
        text = []
        for label in labels:
            t = model.encode_text(tokenizer(PROMPTS[label]).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            text.append(t.mean(dim=0))
        text = torch.stack(text)
        text = (text / text.norm(dim=-1, keepdim=True)).cpu().numpy()
    zero_shot = np.array(labels)[(feats[test] @ text.T).argmax(axis=1)]
    report("zero-shot (test)", groups[test], zero_shot, labels)

    probe = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)
    probe.fit(feats[~test], groups[~test])
    report("probe (test)", groups[test], probe.predict(feats[test]), labels)
    print("\nvýrezy: učenie", int((~test).sum()), "test", int(test.sum()))

    if save_probe:
        import joblib

        # Model na použitie sa učí na všetkých výrezoch; čísla vyššie platia pre test.
        final = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(feats, groups)
        joblib.dump({"probe": final, "labels": labels, "clip": "ViT-B-32-quickgelu/openai"}, save_probe)
        print("uložené:", save_probe)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_crops = sub.add_parser("crops")
    p_crops.add_argument("--out", type=Path, required=True)
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--crops", type=Path, required=True)
    p_eval.add_argument("--save-probe", type=Path)
    args = parser.parse_args()
    if args.command == "crops":
        cmd_crops(args.out)
    else:
        cmd_eval(args.crops, args.save_probe)


if __name__ == "__main__":
    main()
