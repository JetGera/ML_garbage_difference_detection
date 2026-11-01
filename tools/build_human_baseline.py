"""Podklady pre ľudskú základnú čiaru: tie isté páry, ktoré posudzuje hybrid a VLM.

Prečo existuje
--------------
Plán (vast-puzzling-parasol, týždeň 5) to volá najväčšou medzerou práce: bez toho, ako
by pár posúdil človek, sa nedá povedať, či 0.850 hybridu je veľa alebo málo. Stránka
ukazuje 129 párov — 123 z populácie fotografií (`tools/hybrid_population.py`) a 6
generatívnych „po" — a pýta sa na to isté ako VLM (P21), plus priamu otázku, či by
človek upratanie uznal. Porovnanie je teda na tých istých pároch pre všetky tri.

Slepý pokus. Snímky dostanú nepriehľadný kľúč; mená súborov (`AI_after.png`) ani
identifikátory párov sa nepublikujú. Mapovanie kľúč → pár ostáva len lokálne
v `results/human_baseline/key.json` a pri ďalšom behu sa znova použije, aby odpovede
zostali priraditeľné.

    python tools/build_human_baseline.py --fakes <priečinok s eval_hybrid/fakes> \\
        --out <priečinok stránky>
"""
from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
DATASET = _PROJEKT.parent / "Dataset"
PAIRS = _PROJEKT / "results" / "forensics" / "pairs.json"
KEY = _PROJEKT / "results" / "human_baseline" / "key.json"
TEMPLATE = Path(__file__).with_name("human_baseline_template.html")
TILE_H = 700
MAX_W = 1600
LABEL_H = 34


def local(path: str, fakes: Path) -> Path:
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    return fakes / Path(path).name


def labelled(image: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((LABEL_H, image.shape[1], 3), 32, np.uint8)
    cv2.putText(bar, text, (12, LABEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    return np.vstack([bar, image])


def composite(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    def fit(image: np.ndarray, height: int) -> np.ndarray:
        scale = height / image.shape[0]
        return cv2.resize(image, (max(1, round(image.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)

    b, a = fit(before, TILE_H), fit(after, TILE_H)
    width = b.shape[1] + a.shape[1] + 12
    if width > MAX_W:
        height = int(TILE_H * MAX_W / width)
        b, a = fit(before, height), fit(after, height)
    gap = np.full((b.shape[0] + LABEL_H, 12, 3), 255, np.uint8)
    return np.hstack([labelled(b, "PRED"), gap, labelled(a, "PO")])


def load_keys(ids: list[str]) -> dict[str, str]:
    """{id páru: kľúč}. Existujúce kľúče sa nemenia, nové dostanú nepoužitý kľúč."""
    keys: dict[str, str] = json.loads(KEY.read_text(encoding="utf-8")) if KEY.exists() else {}
    rng = random.Random(20260926)
    used = set(keys.values())
    alphabet = string.ascii_lowercase + string.digits
    for pair_id in ids:
        if pair_id in keys:
            continue
        while True:
            candidate = "".join(rng.choice(alphabet) for _ in range(7))
            if candidate not in used:
                break
        keys[pair_id] = candidate
        used.add(candidate)
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fakes", type=Path, required=True, help="lokálna kópia results/eval_hybrid/fakes z klastra")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pairs = [p for p in json.loads(PAIRS.read_text(encoding="utf-8"))
             if p["population"] in ("photo", "generated")]
    keys = load_keys([p["id"] for p in pairs])
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps(keys, indent=1, ensure_ascii=False), encoding="utf-8")

    img_dir = args.out / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for pair in pairs:
        before = cv2.imread(str(local(pair["before"], args.fakes)))
        after = cv2.imread(str(local(pair["after"], args.fakes)))
        if before is None or after is None:
            raise SystemExit(f"chýba snímka pre {pair['id']}")
        out = img_dir / f"{keys[pair['id']]}.jpg"
        cv2.imwrite(str(out), composite(before, after), [cv2.IMWRITE_JPEG_QUALITY, 80])
        total += out.stat().st_size

    # Poradie v zdrojovom kóde nesmie prezrádzať nič o pároch: kľúče sa zamiešajú.
    published = sorted(keys[p["id"]] for p in pairs)
    random.Random(7).shuffle(published)
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__PAIRS__*/[]", json.dumps(published))
    (args.out / "index.html").write_text(html, encoding="utf-8")
    print(f"párov: {len(pairs)}, obrázky spolu {total / 2**20:.1f} MB, stránka: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
