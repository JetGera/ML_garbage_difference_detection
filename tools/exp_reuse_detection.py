"""Experiment: odhalí vektorové porovnanie (embedding) znovu použitú starú fotografiu lepšie ako dHash? (15.11.2026)

Otázka
------
Server dnes hľadá opakovane odovzdané snímky 64-bitovým dHashom (`aplikacia/backend/imageFingerprint.js`):
šedotón → 9×8 px (Jimp) → 64 bitov „ľavý > pravý“. V jednom odovzdaní je zhoda Hamming ≤ 6,
proti databáze Hamming ≤ 8, pričom kandidát z databázy sa nájde len vtedy, ak sa zhoduje aspoň
jedno zo 7 prekrývajúcich sa 16-bitových pásiem (hex okná 4 znakov od pozícií 0,2,…,12).
Chytí teda tú istú fotografiu, ale upravenú kópiu (výrez, otočenie, zrkadlenie, nálepka) zväčša nie.
Literatúra o detekcii kópií uvádza pri veľmi nízkej miere falošných zhôd ~65 % upravených kópií
pre DINOv2 a do ~75 % pre SSCD. Overujeme, či by embedding na našich fotografiách chytil upravené
kópie a zároveň neoznačil poctivé nové snímky toho istého miesta (opakované upratovanie po 7 dňoch
je povolené, „pred“ a „po“ toho istého miesta sa tiež nesmú zhodovať).

Benchmark
---------
Originály: všetky snímky priamo v číselných priečinkoch scén `Dataset/<n>/` (before/after/pile),
bez podpriečinkov (`upscaled`, `*_homography` sú kópie) a bez voľných koláží v koreni
a v `bonus/`; zhodné súbory (md5) sa započítajú raz.

Pozitíva („reuse“, kópia sa musí zhodovať so svojím originálom), 13 úprav na originál:
  crop90 / crop75 / crop60   výrez zachovávajúci pomer strán, 90/75/60 % dĺžky každej strany,
                             náhodná poloha (sid podľa súboru)
  rot+5 / rot-5              otočenie o ±5° a orez na najväčší obdĺžnik bez čiernych rohov (ako editor v telefóne)
  hflip                      vodorovné zrkadlenie
  jpeg50                     opätovné uloženie JPEG q50
  resize1024                 dlhšia strana 1024 px
  bc+20 / bc-20              jas aj kontrast ×1.2 / ×0.8
  overlay                    nálepka (farebný kruh) a riadok textu v náhodnom rohu
  border                     snímka obrazovky: plátno 9:19.5, stavový a navigačný pruh, fotka v strede (PNG)
  combo                      výrez 80 % + otočenie 3° + jas/kontrast ×1.15 + text + 1280 px + JPEG q70
Ostatné kópie sa ukladajú ako JPEG q95. Navyše „natural“: 24 skutočných variantov tých istých fotiek,
ktoré vznikli pri príprave dát (zarovnané/orezané/prevzorkované verzie v `!masks_for_training`
a zväčšenia Upscayl v scénach 53–55) — porovnávajú sa s originálom z koreňa scény.

Negatíva (dvojice rôznych originálov, nesmú sa zhodovať):
  hard        rôzne fotografie tej istej scény: „pred“ proti „po“, „pred 1“ proti „pred 2“ (25, 43–45, 59),
              viac „po“ a kopa (18, 41) — práve takto vyzerá poctivé opakované upratovanie
  generated   „po“ vyrobené generatívnym modelom zo snímky „pred“ (scény 1, 3, 17, 65, 66;
              `results/conformal/derived_afters.json`) — samostatne, zhoda je tu skôr žiaduca
  easy        dvojice z rôznych scén

Metódy: presný dHash servera (volá sa priamo `imageFingerprint.js` cez Node, nič sa neprepisuje),
pHash (DCT 32×32 → 8×8, na porovnanie), kosínusová podobnosť embeddingov DINOv2-L/14 (CLS aj priemer
patchov), CLIP ViT-L/14 (OpenAI), SigLIP2 SO400M/14 a SSCD disc_mixup, ak sú jeho váhy lokálne
(`weights/third_party/sscd/sscd_disc_mixup.torchscript.pt`; bez nich sa SSCD preskočí). Kombinované
pravidlo: súčasné DB pravidlo dHash ALEBO embedding ≥ prah.

Vyhodnotenie: AUC (pozitíva proti hard / easy negatívam), TPR po druhoch úprav pri FPR 1 % a 0,1 %
(prah z hard negatív a zvlášť z easy negatív — hard je len ~150 dvojíc, takže 0,1 % = žiadna
falošná zhoda), miera falošných zhôd dnešných prahov dHash na hard negatívach. Odporúčaný prah sa
volí po skupinách scén: na polovici scén najnižší prah bez falošnej zhody na hard negatívach
a s ≤ 0,1 % na easy, vyhodnotí sa na druhej polovici (a naopak). Meria sa aj čas embeddingu
na jednu snímku na GPU (fp16) a na CPU (fp32, dávka 1).

    python tools/exp_reuse_detection.py                  # celý beh (kópie, hashe, embeddingy, analýza)
    python tools/exp_reuse_detection.py --analyze-only   # len analýza nad uloženými príznakmi

Kópie a medzivýsledky: `runs/exp_reuse/` (gitignored), výsledky: `results/exp_reuse/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # len modely z lokálnej cache
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = None

_PROJEKT = Path(__file__).resolve().parents[1]
DATASET = _PROJEKT.parent / "Dataset"
BACKEND = _PROJEKT.parents[1] / "aplikacia" / "backend"
WORK = _PROJEKT / "runs" / "exp_reuse"
OUT = _PROJEKT / "results" / "exp_reuse"
SSCD_WEIGHTS = _PROJEKT / "weights" / "third_party" / "sscd" / "sscd_disc_mixup.torchscript.pt"

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
TRANSFORMS = ["crop90", "crop75", "crop60", "rot+5", "rot-5", "hflip", "jpeg50", "resize1024",
              "bc+20", "bc-20", "overlay", "border", "combo"]
# „po“ vyrobené generatívnym modelom zo snímky „pred“ (results/conformal/derived_afters.json)
GENERATED_AFTERS = {("1", "AI_after.png"), ("3", "AI_after.png"), ("17", "after_AI.png"),
                    ("65", "after.png"), ("66", "after.png")}
UPSCALED = {"53": "upscaled", "54": "upscayl_png_remacri-4x_3x", "55": "upscayl_png_ultramix-balanced-4x_3x"}

# Pravidlá servera (imageFingerprint.js)
LOCAL_DUP = 6
DB_DUP = 8
BAND_STARTS = [0, 2, 4, 6, 8, 10, 12]


# ---------------------------------------------------------------- zber originálov

def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def role_of(name: str) -> str:
    low = name.lower()
    for role in ("before", "after", "pile"):
        if role in low:
            return role
    return "other"


def collect() -> tuple[list[dict], list[dict]]:
    """Vráti (originály, prirodzené varianty)."""
    originals, seen = [], {}
    scenes = sorted((p for p in DATASET.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    for scene in scenes:
        for f in sorted(scene.iterdir()):
            if not (f.is_file() and f.suffix.lower() in IMG_EXT) or "mask" in f.name.lower():
                continue
            h = md5(f)
            if h in seen:
                continue
            seen[h] = f
            originals.append({"id": f"{scene.name}/{f.name}", "path": str(f), "scene": scene.name,
                              "role": role_of(f.name), "generated": (scene.name, f.name) in GENERATED_AFTERS,
                              "md5": h})
    by_id = {o["id"]: o for o in originals}

    # prirodzené varianty: iné (nie zhodné) súbory tej istej fotky z prípravy dát
    variants = []
    masks = DATASET / "!masks_for_training"
    for scene_dir in sorted(p for p in masks.iterdir() if p.is_dir() and p.name.isdigit()):
        for f in sorted(scene_dir.iterdir()):
            if not (f.is_file() and f.suffix.lower() in IMG_EXT) or "mask" in f.name.lower():
                continue
            h = md5(f)
            if h in seen:
                continue
            ref = by_id.get(f"{scene_dir.name}/{f.name}")
            if ref is None:   # napr. 2/after.png ↔ „after (still garbage on the ground).png“
                cands = [o for o in originals if o["scene"] == scene_dir.name and o["role"] == role_of(f.name)]
                ref = cands[0] if len(cands) == 1 else None
            if ref is not None:
                variants.append({"id": f"masks/{scene_dir.name}/{f.name}", "path": str(f), "of": ref["id"],
                                 "kind": "masks_variant"})
    for scene, sub in UPSCALED.items():
        for f in sorted((DATASET / scene / sub).iterdir()):
            ref = by_id.get(f"{scene}/{f.name}")
            if ref is not None and md5(f) not in seen:
                variants.append({"id": f"{scene}/{sub}/{f.name}", "path": str(f), "of": ref["id"], "kind": "upscaled"})
    return originals, variants


# ---------------------------------------------------------------- úpravy (pozitíva)

def _font(size: int):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def crop_frac(im: Image.Image, frac: float, rng: random.Random) -> Image.Image:
    w, h = im.size
    cw, ch = max(1, round(w * frac)), max(1, round(h * frac))
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return im.crop((x, y, x + cw, y + ch))


def rotate_crop(im: Image.Image, deg: float) -> Image.Image:
    # otočenie a orez na obdĺžnik s pôvodným pomerom strán, ktorý nemá čierne rohy
    w, h = im.size
    a = math.radians(abs(deg))
    scale = 1.0 / (math.cos(a) + math.sin(a) * max(w / h, h / w))
    rot = im.rotate(deg, resample=Image.BICUBIC, expand=False)
    cw, ch = int(w * scale), int(h * scale)
    x, y = (w - cw) // 2, (h - ch) // 2
    return rot.crop((x, y, x + cw, y + ch))


def bright_contrast(im: Image.Image, f: float) -> Image.Image:
    return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(f)).enhance(f)


def resize_long(im: Image.Image, side: int) -> Image.Image:
    w, h = im.size
    s = side / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)


def overlay(im: Image.Image, rng: random.Random, text: bool = True, sticker: bool = True) -> Image.Image:
    im = im.copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    if sticker:
        r = int(min(w, h) * 0.08)
        cx, cy = rng.randint(r, w - r), rng.randint(r, h - r)
        color = rng.choice([(255, 205, 0), (230, 40, 60), (40, 170, 90), (30, 120, 230)])
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(255, 255, 255), width=max(2, r // 10))
        d.ellipse((cx - r // 3 - r // 8, cy - r // 3, cx - r // 3 + r // 8, cy - r // 12), fill=(0, 0, 0))
        d.ellipse((cx + r // 3 - r // 8, cy - r // 3, cx + r // 3 + r // 8, cy - r // 12), fill=(0, 0, 0))
        d.arc((cx - r // 2, cy - r // 6, cx + r // 2, cy + r // 2), 20, 160, fill=(0, 0, 0), width=max(2, r // 10))
    if text:
        size = max(14, int(h * 0.045))
        font = _font(size)
        msg = rng.choice(["CleanSpot 12.11.2026", "upratané!", "#cleanup #zero_waste", "Before"])
        tw = d.textlength(msg, font=font)
        corner = rng.randint(0, 3)
        x = int(w * 0.03) if corner in (0, 2) else int(w - tw - w * 0.03)
        y = int(h * 0.03) if corner in (0, 1) else int(h - size * 1.4 - h * 0.03)
        d.text((x, y), msg, font=font, fill=(255, 255, 255), stroke_width=max(1, size // 12), stroke_fill=(0, 0, 0))
    return im


def screenshot(im: Image.Image, rng: random.Random) -> Image.Image:
    # snímka obrazovky telefónu: 1080 × 2340, stavový pruh, fotka v strede, navigačný pruh
    W, H = 1080, 2340
    bg = rng.choice([(0, 0, 0), (255, 255, 255), (24, 24, 24)])
    fg = (255, 255, 255) if sum(bg) < 300 else (0, 0, 0)
    canvas = Image.new("RGB", (W, H), bg)
    photo = im.copy()
    photo.thumbnail((W, H - 420), Image.LANCZOS)
    canvas.paste(photo, ((W - photo.width) // 2, (H - photo.height) // 2))
    d = ImageDraw.Draw(canvas)
    font = _font(40)
    d.text((48, 28), f"{rng.randint(7, 22)}:{rng.randint(0, 59):02d}", font=font, fill=fg)
    d.rectangle((W - 150, 38, W - 60, 72), outline=fg, width=4)
    d.rectangle((W - 146, 42, W - 146 + rng.randint(20, 84), 68), fill=fg)
    d.text((48, 120), "<  Fotky", font=_font(44), fill=fg)
    for i, x in enumerate((180, 540, 900)):
        d.rounded_rectangle((x - 50, H - 130, x + 50, H - 70), radius=12, outline=fg, width=4)
    d.rounded_rectangle((W // 2 - 140, H - 30, W // 2 + 140, H - 20), radius=5, fill=fg)
    return canvas


def make_copy(im: Image.Image, kind: str, rng: random.Random) -> tuple[Image.Image, str, int]:
    """Vráti (obrázok, formát, kvalita JPEG)."""
    if kind.startswith("crop"):
        return crop_frac(im, int(kind[4:]) / 100, rng), "JPEG", 95
    if kind in ("rot+5", "rot-5"):
        return rotate_crop(im, 5 if kind == "rot+5" else -5), "JPEG", 95
    if kind == "hflip":
        return ImageOps.mirror(im), "JPEG", 95
    if kind == "jpeg50":
        return im, "JPEG", 50
    if kind == "resize1024":
        return resize_long(im, 1024), "JPEG", 95
    if kind == "bc+20":
        return bright_contrast(im, 1.2), "JPEG", 95
    if kind == "bc-20":
        return bright_contrast(im, 0.8), "JPEG", 95
    if kind == "overlay":
        return overlay(im, rng), "JPEG", 95
    if kind == "border":
        return screenshot(im, rng), "PNG", 0
    if kind == "combo":
        out = crop_frac(im, 0.8, rng)
        out = rotate_crop(out, rng.choice([-3, 3]))
        out = bright_contrast(out, 1.15)
        out = overlay(out, rng, sticker=False)
        return resize_long(out, 1280), "JPEG", 70
    raise ValueError(kind)


def load_rgb(path: str) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)   # Jimp na serveri orientáciu EXIF tiež aplikuje (overené)
    return im.convert("RGB")


def generate_copies(originals: list[dict], work: Path) -> list[dict]:
    copies_dir = work / "copies"
    copies_dir.mkdir(parents=True, exist_ok=True)

    def one(o: dict) -> list[dict]:
        out = []
        im = None
        for kind in TRANSFORMS:
            seed = int(hashlib.md5(f"{o['id']}|{kind}".encode()).hexdigest()[:8], 16)
            stem = o["id"].replace("/", "__").replace(" ", "_").rsplit(".", 1)[0]
            ext = ".png" if kind == "border" else ".jpg"
            dst = copies_dir / f"{stem}__{kind.replace('+', 'p').replace('-', 'm')}{ext}"
            if not dst.exists():
                if im is None:
                    im = load_rgb(o["path"])
                img, fmt, q = make_copy(im, kind, random.Random(seed))
                if fmt == "JPEG":
                    img.save(dst, "JPEG", quality=q)
                else:
                    img.save(dst, "PNG", optimize=False, compress_level=3)
            out.append({"id": f"{o['id']}#{kind}", "path": str(dst), "of": o["id"], "kind": kind})
        return out

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(one, originals))
    return [c for group in res for c in group]


# ---------------------------------------------------------------- hashe

NODE_SCRIPT = r"""
// dHash presne tak, ako ho počíta server (aplikacia/backend/imageFingerprint.js)
const fp = require(process.argv[2]);
const fs = require('fs');
const paths = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = {};
let next = 0;
let done = 0;
const t0 = Date.now();
// priebežné ukladanie: prerušený beh nestratí hotové hashe
const save = () => fs.writeFileSync(process.argv[4], JSON.stringify({ hashes: out, count: done, seconds: (Date.now() - t0) / 1000 }));
async function worker() {
  while (next < paths.length) {
    const p = paths[next++];
    const r = await fp.fingerprintImageFile(p);
    out[p] = r ? r.dHash : null;
    done += 1;
    if (done % 25 === 0) { save(); console.log(`dHash ${done}/${paths.length}`); }
  }
}
(async () => {
  await Promise.all(Array.from({ length: Number(process.argv[5] || 1) }, worker));
  save();
})();
"""


def dhash_node(paths: list[str], work: Path, jobs: int = 1) -> tuple[dict, float]:
    cache = work / "dhash.json"
    res = work / "dhash_out.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"hashes": {}, "seconds_per_image": None}
    if res.exists():   # zvyšok prerušeného behu
        try:
            known["hashes"].update(json.loads(res.read_text(encoding="utf-8"))["hashes"])
        except (json.JSONDecodeError, KeyError):
            pass
    todo = [p for p in paths if p not in known["hashes"]]
    if todo:
        js = work / "dhash_node.js"
        js.write_text(NODE_SCRIPT, encoding="utf-8")
        lst = work / "dhash_in.json"
        lst.write_text(json.dumps(todo), encoding="utf-8")
        subprocess.run(["node", str(js), str(BACKEND / "imageFingerprint.js"), str(lst), str(res), str(jobs)],
                       check=True, cwd=str(BACKEND))
        got = json.loads(res.read_text(encoding="utf-8"))
        known["hashes"].update(got["hashes"])
        known["seconds_per_image"] = got["seconds"] / max(1, got["count"]) * jobs   # čas na snímku, 1 vlákno
        cache.write_text(json.dumps(known), encoding="utf-8")
    return known["hashes"], known["seconds_per_image"]


def phash(path: str) -> str:
    # pHash ako imagehash.phash: šedotón, 32×32 (LANCZOS), DCT, ľavý horný 8×8, prah medián
    import cv2
    im = load_rgb(path).convert("L").resize((32, 32), Image.LANCZOS)
    dct = cv2.dct(np.asarray(im, dtype=np.float32))[:8, :8]
    bits = (dct > np.median(dct)).flatten()
    return "".join("%x" % int("".join("1" if b else "0" for b in bits[i:i + 4]), 2) for i in range(0, 64, 4))


def hex_to_bits(hashes: list[str]) -> np.ndarray:
    return np.array([[int(c, 16) >> (3 - k) & 1 for c in h for k in range(4)] for h in hashes], dtype=np.uint8)


def bands(h: str) -> set[str]:
    return {f"{s}:{h[s:s + 4]}" for s in BAND_STARTS}


# ---------------------------------------------------------------- embeddingy

def load_models(device: str, dtype):
    import open_clip
    import timm
    import torch

    models = {}
    # DINOv2-L/14 pri 224 px (pozičné embeddingy sa interpolujú), CLS aj priemer patchov
    m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    cfg = timm.data.resolve_model_data_config(m)
    cfg["input_size"] = (3, 224, 224)       # predvolená konfigurácia váh je 518 px, model je vytvorený pre 224
    tf = timm.data.create_transform(**cfg, is_training=False)
    models["dinov2"] = (m.eval().to(device, dtype), tf)
    for key, (arch, tag) in {"clip_l14": ("ViT-L-14", "openai"),
                             "siglip2_so400m": ("ViT-SO400M-14-SigLIP2", "webli")}.items():
        cm, _, tf = open_clip.create_model_and_transforms(arch, pretrained=tag)
        models[key] = (cm.eval().to(device, dtype), tf)
    if SSCD_WEIGHTS.exists():
        import torchvision.transforms as T
        # SSCD vždy vo FP32: vo FP16 kolabuje na konštantný vektor (GeM pooling, kosínus 1,0 pre všetky dvojice)
        sm = torch.jit.load(str(SSCD_WEIGHTS), map_location=device).float()
        tf = T.Compose([T.Resize(288), T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        models["sscd"] = (sm.eval(), tf)
    return models


def run_model(key: str, model, x):
    import torch
    with torch.no_grad():
        if key == "dinov2":
            tok = model.forward_features(x)
            return {"dinov2_cls": tok[:, 0], "dinov2_patchmean": tok[:, model.num_prefix_tokens:].mean(1)}
        if key == "sscd":
            return {"sscd": model(x)}
        return {key: model.encode_image(x)}


def embed_all(paths: list[str], work: Path, batch: int = 16, extra_flip: set[str] | None = None) -> dict:
    """Embeddingy pre všetky cesty (+ zrkadlené originály s kľúčom 'flip:<cesta>'), cache v npz."""
    import torch

    cache = work / "embeddings.npz"
    store: dict[str, dict[str, np.ndarray]] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = z["store"].item()
    keys = list(paths) + [f"flip:{p}" for p in sorted(extra_flip or [])]
    todo = [k for k in keys if k not in store]
    if not todo:
        return store
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    models = load_models(device, dtype)

    def prep(k: str):
        im = load_rgb(k[5:] if k.startswith("flip:") else k)
        if k.startswith("flip:"):
            im = ImageOps.mirror(im)
        im.thumbnail((1600, 1600), Image.LANCZOS)   # urýchlenie; modely aj tak pracujú pri 224–288 px
        return {name: tf(im) for name, (_, tf) in models.items()}

    with ThreadPoolExecutor(max_workers=3) as ex:
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            tensors = list(ex.map(prep, chunk))
            feats: dict[str, list] = {k: {} for k in chunk}
            for name, (model, _) in models.items():
                if name == "sscd":   # rôzne pomery strán → po jednom
                    for k, t in zip(chunk, tensors):
                        out = run_model(name, model, t[name].unsqueeze(0).to(device, torch.float32))
                        for mk, v in out.items():
                            feats[k][mk] = v[0].float().cpu().numpy()
                    continue
                x = torch.stack([t[name] for t in tensors]).to(device, dtype)
                out = run_model(name, model, x)
                for mk, v in out.items():
                    v = v.float().cpu().numpy()
                    for i, k in enumerate(chunk):
                        feats[k][mk] = v[i]
            for k in chunk:
                store[k] = {mk: (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32) for mk, v in feats[k].items()}
            print(f"  embeddingy {min(start + batch, len(todo))}/{len(todo)}", flush=True)
            if (start // batch) % 20 == 19:   # priebežné ukladanie
                np.savez(cache, store=np.array(store, dtype=object))
    np.savez(cache, store=np.array(store, dtype=object))
    del models
    torch.cuda.empty_cache()
    return store


def time_models(sample: list[str], work: Path) -> dict:
    """Čas embeddingu na snímku: GPU fp16 (dávka 1 aj 16) a CPU fp32 (dávka 1)."""
    import torch

    res = {}
    imgs = [load_rgb(p) for p in sample]
    t0 = time.perf_counter()
    for p in sample[:8]:
        load_rgb(p)
    res["decode_full_res_ms"] = (time.perf_counter() - t0) / 8 * 1000
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        dtype = torch.float16 if device == "cuda" else torch.float32
        models = load_models(device, dtype)
        for name, (model, tf) in models.items():
            t0 = time.perf_counter()
            xs = [tf(im) for im in imgs]
            prep_ms = (time.perf_counter() - t0) / len(imgs) * 1000
            n = 4 if device == "cpu" else len(imgs)
            run_model(name, model, xs[0].unsqueeze(0).to(device, dtype))   # zahriatie
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for x in xs[:n]:
                run_model(name, model, x.unsqueeze(0).to(device, dtype))
            if device == "cuda":
                torch.cuda.synchronize()
            b1 = (time.perf_counter() - t0) / n * 1000
            entry = {"preprocess_ms": round(prep_ms, 1), "forward_ms_batch1": round(b1, 1)}
            if device == "cuda" and name != "sscd":
                x = torch.stack(xs[:16]).to(device, dtype)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                run_model(name, model, x)
                torch.cuda.synchronize()
                entry["forward_ms_per_image_batch16"] = round((time.perf_counter() - t0) / len(xs[:16]) * 1000, 1)
            res[f"{name}@{device}"] = entry
            print(f"  čas {name}@{device}: {entry}", flush=True)
        del models
        if device == "cuda":
            torch.cuda.empty_cache()
    res["cpu_threads"] = torch.get_num_threads()
    return res


# ---------------------------------------------------------------- metriky

def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):           # priemerné poradie pri zhodách
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def thr_for_fpr(neg: np.ndarray, fpr: float) -> float:
    """Najnižší prah t (zhoda = skóre ≥ t), pri ktorom podiel negatív ≥ t nepresiahne fpr."""
    k = int(math.floor(fpr * len(neg) + 1e-9))
    if k >= len(neg):
        return -np.inf
    s = np.sort(neg)[::-1]
    return float(np.nextafter(s[k], np.inf))


def rate(x: np.ndarray, t: float) -> float:
    return float((x >= t).mean()) if len(x) else float("nan")


# ---------------------------------------------------------------- hlavný beh

def build_pairs(originals: list[dict]):
    hard, gen, easy = [], [], []
    n = len(originals)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = originals[i], originals[j]
            if a["scene"] != b["scene"]:
                easy.append((i, j))
            elif (a["generated"] or b["generated"]) and {a["role"], b["role"]} == {"before", "after"}:
                gen.append((i, j))
            else:
                hard.append((i, j))
    return hard, gen, easy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    originals, variants = collect()
    print(f"originály: {len(originals)} zo {len({o['scene'] for o in originals})} scén, prirodzené varianty: {len(variants)}")
    copies = generate_copies(originals, args.work)
    print(f"kópie: {len(copies)}")
    queries = copies + variants
    all_paths = [o["path"] for o in originals] + [q["path"] for q in queries]

    dh, dh_sec = dhash_node(all_paths, args.work)
    ph_cache = args.work / "phash.json"
    ph = json.loads(ph_cache.read_text(encoding="utf-8")) if ph_cache.exists() else {}
    missing = [p for p in all_paths if p not in ph]
    if missing:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=3) as ex:
            for p, h in zip(missing, ex.map(phash, missing)):
                ph[p] = h
        print(f"pHash {len(missing)} snímok za {time.perf_counter() - t0:.0f} s")
        ph_cache.write_text(json.dumps(ph), encoding="utf-8")

    emb = embed_all(all_paths, args.work, batch=args.batch, extra_flip={o["path"] for o in originals})
    emb_methods = sorted(next(iter(emb.values())).keys())

    timing_path = args.work / "timing.json"
    if not args.no_timing and not args.analyze_only and not timing_path.exists():
        sample = [o["path"] for o in originals if o["path"].lower().endswith(".jpg")][:16]
        timing = time_models(sample, args.work)
        timing["dhash_node_ms_per_image"] = round(dh_sec * 1000, 1) if dh_sec else None
        timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}

    # ---------------- skóre dvojíc
    oid = {o["id"]: i for i, o in enumerate(originals)}
    hard, gen, easy = build_pairs(originals)
    pos_pairs = [(q["path"], oid[q["of"]], q["kind"]) for q in queries]
    print(f"pozitíva {len(pos_pairs)}, hard {len(hard)}, generated {len(gen)}, easy {len(easy)}")

    obits = {m: hex_to_bits([(dh if m == "dhash" else ph)[o["path"]] for o in originals]) for m in ("dhash", "phash")}

    def ham(m, path, j):
        hh = (dh if m == "dhash" else ph)[path]
        return int((hex_to_bits([hh])[0] != obits[m][j]).sum())

    O = {m: np.stack([emb[o["path"]][m] for o in originals]) for m in emb_methods}
    OF = {m: np.stack([emb["flip:" + o["path"]][m] for o in originals]) for m in emb_methods}

    scores: dict[str, dict[str, np.ndarray]] = {}
    for m in ("dhash", "phash"):
        scores[m] = {
            "pos": np.array([-ham(m, p, j) for p, j, _ in pos_pairs], dtype=float),
            "hard": np.array([-(obits[m][i] != obits[m][j]).sum() for i, j in hard], dtype=float),
            "gen": np.array([-(obits[m][i] != obits[m][j]).sum() for i, j in gen], dtype=float),
            "easy": np.array([-(obits[m][i] != obits[m][j]).sum() for i, j in easy], dtype=float),
        }
    for m in emb_methods:
        S = O[m] @ O[m].T
        Q = np.stack([emb[p][m] for p, _, _ in pos_pairs])
        idx = np.array([j for _, j, _ in pos_pairs])
        scores[m] = {"pos": (Q * O[m][idx]).sum(1),
                     "hard": np.array([S[i, j] for i, j in hard]),
                     "gen": np.array([S[i, j] for i, j in gen]),
                     "easy": np.array([S[i, j] for i, j in easy])}
        # zrkadlovo invariantné porovnanie: max(cos(q, r), cos(q, flip r)); pri negatívach symetricky
        SF = O[m] @ OF[m].T
        SM = np.maximum(S, np.maximum(SF, SF.T))
        scores[m + "+flip"] = {"pos": np.maximum(scores[m]["pos"], (Q * OF[m][idx]).sum(1)),
                               "hard": np.array([SM[i, j] for i, j in hard]),
                               "gen": np.array([SM[i, j] for i, j in gen]),
                               "easy": np.array([SM[i, j] for i, j in easy])}
    kinds = np.array([k for _, _, k in pos_pairs])
    kind_list = TRANSFORMS + sorted({q["kind"] for q in variants})

    # súčasné pravidlá servera
    def db_rule(hq: str, hr: str) -> bool:
        d = int((hex_to_bits([hq])[0] != hex_to_bits([hr])[0]).sum())
        return d <= DB_DUP and bool(bands(hq) & bands(hr))

    oh = [dh[o["path"]] for o in originals]
    server = {
        "pos_db": np.array([db_rule(dh[p], oh[j]) for p, j, _ in pos_pairs]),
        "pos_local": scores["dhash"]["pos"] >= -LOCAL_DUP,
        "pos_ham8": scores["dhash"]["pos"] >= -DB_DUP,
    }
    neg_rules = {}
    for name, pairs in (("hard", hard), ("gen", gen), ("easy", easy)):
        neg_rules[name] = {
            "db": np.array([db_rule(oh[i], oh[j]) for i, j in pairs]),
            "local": scores["dhash"][name] >= -LOCAL_DUP,
        }

    def per_kind(mask_pos: np.ndarray) -> dict:
        return {k: round(float(mask_pos[kinds == k].mean()), 4) for k in kind_list if (kinds == k).any()} | {
            "all_synthetic": round(float(mask_pos[np.isin(kinds, TRANSFORMS)].mean()), 4)}

    results = {"dataset": {"originals": len(originals), "scenes": len({o["scene"] for o in originals}),
                           "copies": len(copies), "natural_variants": len(variants), "positives": len(pos_pairs),
                           "hard_negatives": len(hard), "generated_pairs": len(gen), "easy_negatives": len(easy)},
               "server_dhash_rules": {}, "methods": {}, "timing": timing}

    rs = results["server_dhash_rules"]
    rs["db_rule_ham<=8_and_band"] = {"tpr": per_kind(server["pos_db"]),
                                     "fmr_hard": float(neg_rules["hard"]["db"].mean()),
                                     "fmr_generated": float(neg_rules["gen"]["db"].mean()),
                                     "fmr_easy": float(neg_rules["easy"]["db"].mean())}
    rs["local_rule_ham<=6"] = {"tpr": per_kind(server["pos_local"]),
                               "fmr_hard": float(neg_rules["hard"]["local"].mean()),
                               "fmr_generated": float(neg_rules["gen"]["local"].mean()),
                               "fmr_easy": float(neg_rules["easy"]["local"].mean())}
    rs["ham<=8_without_band"] = {"tpr": per_kind(server["pos_ham8"])}
    rs["dhash_distance_median_by_kind"] = {k: float(np.median(-scores["dhash"]["pos"][kinds == k])) for k in kind_list}
    rs["hard_negatives_dhash_min_distance"] = float(-scores["dhash"]["hard"].max())
    rs["hard_negative_db_matches"] = [f"{originals[i]['id']} ~ {originals[j]['id']}"
                                      for (i, j), f in zip(hard, neg_rules["hard"]["db"]) if f]
    rs["hard_negative_local_matches"] = [f"{originals[i]['id']} ~ {originals[j]['id']}"
                                         for (i, j), f in zip(hard, neg_rules["hard"]["local"]) if f]

    # scény na dve polovice (skupinové vyhodnotenie prahu)
    scenes = sorted({o["scene"] for o in originals}, key=int)
    rnd = random.Random(args.seed)
    rnd.shuffle(scenes)
    half = [set(scenes[: len(scenes) // 2]), set(scenes[len(scenes) // 2:])]
    pos_scene = np.array([originals[j]["scene"] for _, j, _ in pos_pairs])
    hard_scene = np.array([originals[i]["scene"] for i, _ in hard])
    easy_sc = np.array([(originals[i]["scene"], originals[j]["scene"]) for i, j in easy])

    def in_half(arr, h):
        return np.array([s in h for s in arr])

    def easy_in(h):
        return np.array([a in h and b in h for a, b in easy_sc])

    def calib(sc, hmask, emask):
        # najnižší prah: 0 falošných zhôd na hard negatívach a ≤ 0,1 % na easy (v kalibračnej polovici)
        return max(thr_for_fpr(sc["hard"][hmask], 0.0), thr_for_fpr(sc["easy"][emask], 0.001))

    for m, sc in scores.items():
        r: dict = {"auc_vs_hard": auc(sc["pos"], sc["hard"]), "auc_vs_easy": auc(sc["pos"], sc["easy"]),
                   "auc_by_kind_vs_hard": {k: round(auc(sc["pos"][kinds == k], sc["hard"]), 4) for k in kind_list}}
        for basis in ("hard", "easy"):
            for fpr in (0.01, 0.001):
                t = thr_for_fpr(sc[basis], fpr)
                r[f"at_fpr{fpr * 100:g}%_{basis}"] = {
                    "threshold": t, "tpr": per_kind(sc["pos"] >= t),
                    "fmr_hard": rate(sc["hard"], t), "fmr_generated": rate(sc["gen"], t), "fmr_easy": rate(sc["easy"], t)}
        # skupinové vyhodnotenie
        folds, tp, n_pos, fh, nh, fe, ne = [], np.zeros(len(pos_pairs), bool), 0, 0, 0, 0, 0
        tested = np.zeros(len(pos_pairs), bool)
        for a, b in ((0, 1), (1, 0)):
            t = calib(sc, in_half(hard_scene, half[a]), easy_in(half[a]))
            pm, hm, em = in_half(pos_scene, half[b]), in_half(hard_scene, half[b]), easy_in(half[b])
            tp[pm] = sc["pos"][pm] >= t
            tested |= pm
            fh += int((sc["hard"][hm] >= t).sum()); nh += int(hm.sum())
            fe += int((sc["easy"][em] >= t).sum()); ne += int(em.sum())
            folds.append({"calib_half": a, "threshold": t,
                          "test_tpr_synthetic": float((sc["pos"][pm & np.isin(kinds, TRANSFORMS)] >= t).mean()),
                          "test_fmr_hard": float((sc["hard"][hm] >= t).mean()),
                          "test_fp_hard": int((sc["hard"][hm] >= t).sum()), "test_n_hard": int(hm.sum())})
        r["scene_cv"] = {"folds": folds, "tpr": per_kind(np.where(tested, tp, False)),
                         "fmr_hard": fh / nh, "fp_hard": fh, "n_hard": nh, "fmr_easy": fe / ne, "fp_easy": fe,
                         "n_easy": ne}
        t_all = calib(sc, np.ones(len(hard), bool), np.ones(len(easy), bool))
        r["recommended_threshold_all_scenes"] = t_all
        r["hard_negative_max"] = float(sc["hard"].max())
        r["hard_negative_top5"] = [{"pair": f"{originals[hard[i][0]]['id']} ~ {originals[hard[i][1]]['id']}",
                                    "score": round(float(sc["hard"][i]), 4)} for i in np.argsort(-sc["hard"])[:5]]
        r["easy_negative_top3"] = [{"pair": f"{originals[easy[i][0]]['id']} ~ {originals[easy[i][1]]['id']}",
                                    "score": round(float(sc["easy"][i]), 4)} for i in np.argsort(-sc["easy"])[:3]]
        r["positive_quantiles_by_kind"] = {k: [round(float(q), 4) for q in np.quantile(sc["pos"][kinds == k], [0.05, 0.5])]
                                           for k in kind_list}
        r["generated_scores"] = [round(float(x), 4) for x in sc["gen"]]
        results["methods"][m] = r

    # kombinované pravidlo: DB pravidlo dHash ALEBO embedding ≥ prah (prah zo skupinovej kalibrácie)
    comb = {}
    for m in emb_methods + [m + "+flip" for m in emb_methods]:
        sc = scores[m]
        tested_tp = np.zeros(len(pos_pairs), bool)
        fh = nh = 0
        for a, b in ((0, 1), (1, 0)):
            t = calib(sc, in_half(hard_scene, half[a]), easy_in(half[a]))
            pm, hm = in_half(pos_scene, half[b]), in_half(hard_scene, half[b])
            tested_tp[pm] = (sc["pos"][pm] >= t) | server["pos_db"][pm]
            fh += int(((sc["hard"][hm] >= t) | neg_rules["hard"]["db"][hm]).sum()); nh += int(hm.sum())
        comb[m] = {"tpr": per_kind(tested_tp), "fmr_hard": fh / nh}
    results["combined_dhash_or_embedding_scene_cv"] = comb
    results["scene_halves"] = [sorted(h, key=int) for h in half]
    results["originals"] = [{k: o[k] for k in ("id", "scene", "role", "generated")} for o in originals]
    results["natural_variants"] = [{k: v[k] for k in ("id", "of", "kind")} for v in variants]

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else round(float(x), 6)
        if isinstance(x, np.integer):
            return int(x)
        return x

    (args.out / "results.json").write_text(json.dumps(clean(results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"uložené {args.out / 'results.json'}")

    # krátky prehľad
    print(f"\n{'metóda':<26}{'AUC hard':>9}{'TPR@CV':>8}{'FMR hard CV':>13}{'prah':>9}")
    for m, r in results["methods"].items():
        cv = r["scene_cv"]
        print(f"{m:<26}{r['auc_vs_hard']:>9.3f}{cv['tpr']['all_synthetic']:>8.3f}{cv['fmr_hard']:>13.3f}"
              f"{r['recommended_threshold_all_scenes']:>9.3f}")
    print(f"dHash DB pravidlo: TPR {rs['db_rule_ham<=8_and_band']['tpr']['all_synthetic']:.3f}, "
          f"FMR hard {rs['db_rule_ham<=8_and_band']['fmr_hard']:.3f}")


if __name__ == "__main__":
    main()
