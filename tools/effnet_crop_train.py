"""Dotrénovanie EfficientNet-B2 na výrezoch z `tools/effnet_crop_data.py`, po foldoch scén.

Začína sa od váh ImageNet, nie od `weights/efficientnet_best.pt`: ten sa učil na väčšine
tých istých scén a model foldu by ich tak videl. Nastavenie je pevné vopred (epochy, lr,
augmentácia) a nevyberá sa podľa testovacích dvojíc; ukladá sa posledná epocha.

    python tools/effnet_crop_train.py --data <výrezy> --fold 2 --out weights/effnet_crops_fold2.pt
    python tools/effnet_crop_train.py --data <výrezy> --fold -1 --out weights/effnet_crops_all.pt

Výstup má formát, ktorý načíta EfficientNetClsRunner (model_name, image_size, state_dict).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_PROJEKT = Path(__file__).resolve().parents[1]
MODEL, SIZE = "efficientnet_b2", 384
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Crops(Dataset):
    def __init__(self, root: Path, items: list[tuple[str, int]], train: bool):
        self.root, self.items = root, items
        aug = [transforms.RandomResizedCrop(SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
               transforms.RandomHorizontalFlip(),
               transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03)] if train else []
        self.tf = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, label = self.items[i]
        return self.tf(Image.open(self.root / name).convert("RGB")), label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, help="vynechaný fold; -1 = všetky scény")
    parser.add_argument("--folds", type=Path, default=_PROJEKT / "results" / "cv" / "folds.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    fold_of = {g: f["fold"] for f in folds for g in f["groups"]}
    unknown = {m["group"] for m in manifest.values()} - set(fold_of)
    if unknown:
        raise SystemExit(f"skupiny mimo folds.json: {sorted(unknown)}")
    items = [(name, int(m["label"] == "dirty")) for name, m in manifest.items()
             if args.fold < 0 or fold_of[m["group"]] != args.fold]
    n_dirty = sum(label for _, label in items)
    print(f"fold {args.fold}: výrezov {len(items)} (znečistené {n_dirty}, čisté {len(items) - n_dirty}), "
          f"skupín {len({manifest[n]['group'] for n, _ in items})}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(MODEL, pretrained=True, num_classes=2).to(device)
    loader = DataLoader(Crops(args.data, items, train=True), batch_size=args.batch, shuffle=True,
                        num_workers=8, drop_last=True, pin_memory=True)
    # Triedy sú v pomere ~1 : 3; váha straty ich vyrovná bez prevzorkovania.
    weight = torch.tensor([len(items) / (2 * (len(items) - n_dirty)), len(items) / (2 * n_dirty)], device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * len(loader),
                                                    pct_start=0.15)
    for epoch in range(args.epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y); total += len(y); correct += int((logits.argmax(1) == y).sum())
        print(f"epocha {epoch + 1}/{args.epochs}: strata {loss_sum / total:.4f}, presnosť na tréningu {correct / total:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": MODEL, "image_size": SIZE, "state_dict": model.state_dict(),
                "extra": {"fold": args.fold, "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
                          "n_crops": len(items), "n_dirty": n_dirty, "source": "tools/effnet_crop_train.py"}},
               args.out)
    print(f"uložené {args.out}")


if __name__ == "__main__":
    main()
