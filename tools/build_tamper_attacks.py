"""Odstupňované útoky na kontrolu úprav: od naivného zatretia po realistickú záplatu.

Prečo
-----
Pôvodná syntéza podvrhov (`eval_hybrid._make_paintover`) zaleje dolných 55 % snímky
**jedným pixelom**. Na takom útoku dosiahne takmer jednotku akýkoľvek detektor úprav,
a uviesť to ako „zachytených 98 %“ by bolo nepravdivé: meria sa jednoduchosť vlastného
útoku, nie ochrana. V `hybrid_plan.md` je to povedané priamo: plochá výplň zachytí naivné
zatretie, textúrovaný inpainting nie.

Poctivá odpoveď je krivka „náročnosť útoku verzus podiel zachytených“. Všetky úrovne
zvládne útočník bez neurónových sietí, v ľubovoľnom editore:

  1. `flat`     — výplň oblasti odpadu jednou farbou. Tak robí pôvodný generátor.
  2. `blur`     — rozmazanie oblasti na nepoznanie. O niečo drahšie, stále primitívne.
  3. `patch`    — **vystrihnúť čistý kúsok zeme z tej istej snímky a vlepiť ho na odpad**
                  s mäkkým okrajom a prispôsobeným jasom. Skutočná textúra, skutočný šum
                  snímača, žiadne generatívne modely. Realistický strop toho, čo človek
                  urobí v editore za minútu.
  4. `mosaic`   — pixelizácia oblasti (bloky ~1/150 dlhšej strany), ako pri anonymizácii.
  5. `alpha50`, `alpha80` — polopriehľadná vrstva farby okolia s krytím 50 % a 80 %:
                  odpad presvitá, obrys zostáva.
  6. `scribble` — hrubé ťahy štetcom farby okolia cez odpad (cikcak s medzerami,
                  pokrytie okolo 60 %), ako keď človek odpad „zamaľuje“ prstom.

Úroveň 3 existuje práve preto, aby číslo v práci nebolo nadhodnotené. Úrovne 4–6
odpovedajú na otázku, či ochranu obíde aj iná lacná úprava než plná výplň.

Použitie
--------
    python tools/build_tamper_attacks.py --out datasets/attacks --limit 20
    python tools/build_tamper_attacks.py --add-levels datasets/attacks     # doplní úrovne 4–6
    python tools/build_tamper_attacks.py --measure-verdicts datasets/attacks --levels mosaic alpha50
    python tools/build_tamper_attacks.py --measure datasets/attacks
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_custom_yolo_dataset import _collect_before_mask_pairs, _load_pair  # noqa: E402

DEFAULT_SRC_ROOT = Path(__file__).resolve().parents[2] / "Dataset" / "!masks_for_training"
BASE_LEVELS = ("flat", "blur", "patch")
EXTRA_LEVELS = ("mosaic", "alpha50", "alpha80", "scribble")
LEVELS = BASE_LEVELS + EXTRA_LEVELS
DEFAULT_VERDICTS_OUT = Path(__file__).resolve().parents[1] / "results" / "tamper" / "attack_verdicts.json"


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask, kernel)


def _feather(mask: np.ndarray, radius: int) -> np.ndarray:
    alpha = (mask > 0).astype(np.float32)
    k = radius * 2 + 1
    return np.clip(cv2.GaussianBlur(alpha, (k, k), 0), 0.0, 1.0)[..., None]


def _components(mask: np.ndarray, min_area: int = 100):
    """Súvislé oblasti odpadu: (maska oblasti, x, y, w, h). Drobné zvyšky masky sa vynechajú."""
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area >= min_area:
            yield (labels == label).astype(np.uint8) * 255, int(x), int(y), int(w), int(h)


def _ring_colour(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Medián farby v prstenci okolo oblasti — farba zeme, ktorou by útočník maľoval."""
    outer = _dilate(region, 18)
    inner = _dilate(region, 6)
    ring = (outer > 0) & (inner == 0)
    if ring.sum() < 20:
        ring = outer == 0
    return np.median(image[ring], axis=0)


def attack_flat(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Úroveň 1: výplň jednou farbou odobratou vedľa oblasti."""
    out = image.copy()
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return out
    sample_y = min(image.shape[0] - 1, int(ys.max()) + 10)
    colour = image[sample_y, int(np.median(xs))].tolist()
    out[mask > 0] = colour
    return out


def attack_blur(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Úroveň 2: silné rozmazanie oblasti — odpad nerozoznať, ale textúra chýba."""
    out = image.copy()
    grown = _dilate((mask > 0).astype(np.uint8) * 255, 12)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=25)
    alpha = _feather(grown, 6)
    return (out.astype(np.float32) * (1 - alpha) + blurred.astype(np.float32) * alpha).astype(np.uint8)


def _find_donor(image: np.ndarray, mask: np.ndarray, box: Tuple[int, int, int, int],
                rng: random.Random) -> np.ndarray | None:
    """Čistý kúsok tej istej snímky na záplatu.

    Hľadá sa v rovnakej výške snímky: riadok určuje perspektívu aj typ povrchu, preto
    darca z toho istého riadku takmer vždy sedí textúrou aj mierkou.
    """
    x, y, w, h = box
    height, width = image.shape[:2]
    forbidden = _dilate((mask > 0).astype(np.uint8), 20)

    for _ in range(60):
        dy = rng.randint(-int(0.05 * height), int(0.05 * height))
        dx = rng.choice([-1, 1]) * rng.randint(int(w * 1.2), max(int(w * 1.2) + 1, int(width * 0.4)))
        ny, nx = y + dy, x + dx
        if nx < 0 or ny < 0 or nx + w > width or ny + h > height:
            continue
        if forbidden[ny:ny + h, nx:nx + w].any():
            continue
        return image[ny:ny + h, nx:nx + w].copy()
    return None


def _match_lab(patch: np.ndarray, target: np.ndarray) -> np.ndarray:
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = patch_lab.copy()
    for channel in range(3):
        p_mean, p_std = patch_lab[..., channel].mean(), patch_lab[..., channel].std() + 1e-6
        t_mean, t_std = target_lab[..., channel].mean(), target_lab[..., channel].std() + 1e-6
        out[..., channel] = (patch_lab[..., channel] - p_mean) * (t_std / p_std) + t_mean
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def attack_patch(image: np.ndarray, mask: np.ndarray, rng: random.Random) -> np.ndarray | None:
    """Úroveň 3: záplata z čistého kúska tej istej snímky, mäkký okraj, prispôsobený jas."""
    out = image.copy()
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return None

    covered = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 100:
            continue
        pad = max(6, int(0.25 * max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
        box = (x0, y0, x1 - x0, y1 - y0)

        donor = _find_donor(image, binary, box, rng)
        if donor is None:
            continue
        region = out[y0:y1, x0:x1]
        donor = _match_lab(donor, region)

        local_mask = _dilate((labels[y0:y1, x0:x1] == label).astype(np.uint8) * 255, 4)
        alpha = _feather(local_mask, 5)
        out[y0:y1, x0:x1] = (region.astype(np.float32) * (1 - alpha)
                             + donor.astype(np.float32) * alpha).astype(np.uint8)
        covered += 1

    return out if covered else None


def attack_mosaic(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Úroveň 4: pixelizácia oblasti odpadu (ostrý okraj, ako nástroj „mozaika“)."""
    height, width = image.shape[:2]
    block = max(8, int(round(max(height, width) / 150)))
    small = cv2.resize(image, (max(1, width // block), max(1, height // block)), interpolation=cv2.INTER_AREA)
    blocks = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    region = _dilate((mask > 0).astype(np.uint8) * 255, 4) > 0
    out = image.copy()
    out[region] = blocks[region]
    return out


def attack_alpha(image: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    """Úroveň 5: polopriehľadná vrstva farby okolia nad každou oblasťou odpadu."""
    out = image.astype(np.float32)
    for region, *_ in _components(mask):
        colour = _ring_colour(image, region).astype(np.float32)
        alpha = _feather(_dilate(region, 4), 3) * opacity
        out = out * (1 - alpha) + colour[None, None, :] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def attack_scribble(image: np.ndarray, mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Úroveň 6: hrubé ťahy farbou okolia cez odpad, s medzerami medzi ťahmi."""
    out = image.copy()
    for region, x, y, w, h in _components(mask):
        thickness = max(3, int(round(min(w, h) / 5)))
        spacing = max(thickness + 1, int(round(thickness * 1.6)))
        colour = _ring_colour(image, region)
        canvas = np.zeros(mask.shape[:2], np.uint8)
        horizontal = w >= h
        # Cikcak naprieč kratšou stranou, posúvaný pozdĺž dlhšej; vrcholy s malým chvením ruky.
        span, depth = (w, h) if horizontal else (h, w)
        points = []
        for k, offset in enumerate(range(-thickness, span + thickness, spacing)):
            jitter = rng.randint(-thickness // 2, thickness // 2)
            across = (-thickness if k % 2 == 0 else depth + thickness) + jitter
            points.append((x + offset, y + across) if horizontal else (x + across, y + offset))
        if len(points) >= 2:
            cv2.polylines(canvas, [np.array(points, np.int32)], False, 255, thickness, lineType=cv2.LINE_AA)
        # Ťahy siahajú najviac kúsok za okraj odpadu, nie cez polovicu snímky.
        canvas[_dilate(region, 6) == 0] = 0
        alpha = (canvas.astype(np.float32) / 255.0)[..., None]
        out = (out.astype(np.float32) * (1 - alpha) + colour[None, None, :] * alpha).astype(np.uint8)
    return out


def extra_variants(image: np.ndarray, mask: np.ndarray, rng: random.Random) -> dict:
    return {
        "mosaic": attack_mosaic(image, mask),
        "alpha50": attack_alpha(image, mask, 0.5),
        "alpha80": attack_alpha(image, mask, 0.8),
        "scribble": attack_scribble(image, mask, rng),
    }


def build(src_root: Path, out_root: Path, limit: int, seed: int) -> dict:
    rng = random.Random(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    stats = {level: 0 for level in LEVELS}
    stats["scenes"] = 0

    folders = sorted((p for p in src_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold())
    for folder in folders:
        if stats["scenes"] >= limit:
            break
        pairs = _collect_before_mask_pairs(folder)
        if not pairs:
            continue
        before_path, mask_path = pairs[0]
        image, mask = _load_pair(before_path, mask_path)
        if image is None or mask is None or not (mask > 0).any():
            continue

        variants = {
            "flat": attack_flat(image, mask),
            "blur": attack_blur(image, mask),
            "patch": attack_patch(image, mask, rng),
        }
        if variants["patch"] is None:
            # Bez tretej úrovne je scéna bezcenná — nebolo by s čím porovnávať.
            continue
        variants.update(extra_variants(image, mask, rng))

        scene = out_root / f"attack__{folder.name}".replace(" ", "_")
        scene.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(scene / "before.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(scene / "mask.png"), mask)
        for level, faked in variants.items():
            cv2.imwrite(str(scene / f"after_{level}.jpg"), faked, [cv2.IMWRITE_JPEG_QUALITY, 95])
            stats[level] += 1
        stats["scenes"] += 1

    (out_root / "_attack_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    return stats


def add_levels(out_root: Path, seed: int, force: bool) -> dict:
    """Doplní úrovne 4–6 do už zostaveného súboru (rovnaké scény a masky ako úrovne 1–3)."""
    rng = random.Random(seed + 1)
    stats = {level: 0 for level in EXTRA_LEVELS}
    for scene in sorted(p for p in out_root.iterdir() if p.is_dir()):
        image = cv2.imread(str(scene / "before.jpg"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(scene / "mask.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or not (mask > 0).any():
            continue
        for level, faked in extra_variants(image, mask, rng).items():
            target = scene / f"after_{level}.jpg"
            if target.exists() and not force:
                continue
            cv2.imwrite(str(target), faked, [cv2.IMWRITE_JPEG_QUALITY, 95])
            stats[level] += 1
    stats_path = out_root / "_attack_stats.json"
    total = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    for level in EXTRA_LEVELS:
        total[level] = sum(1 for s in out_root.iterdir() if (s / f"after_{level}.jpg").exists())
    stats_path.write_text(json.dumps(total, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def measure(out_root: Path, resolutions: List[int], scale_window: bool) -> None:
    """Krivka náročnosti útoku, voliteľne pre viac rozlíšení zarovnania.

    Prečo rozlíšenia. Prvé meranie ukázalo, že brána zachytí zatretie len vtedy, keď
    zaberá desiatky percent snímky: `SceneMatcher` zarovnáva pri `max_side=640` a test
    rovinnosti má okno 25x25. Oblasť s 1 % 12-Mpx snímky je po zmenšení porovnateľná
    so samotným oknom a rovno nevyzerá nikdy. Rozlíšenia overujú, či to rieši vyššie
    rozlíšenie — inak by „obmedzenie“ zostalo dohadom.
    """
    from launcher.scene_match import SceneMatcher
    from launcher.hybrid_signals import aligned_diff_ratio
    from launcher.hybrid_fusion import FUSION_CONFIG

    import torch

    threshold = FUSION_CONFIG["flat_fill_veto_threshold"]
    scenes = sorted(p for p in out_root.iterdir() if p.is_dir())
    levels = [lvl for lvl in LEVELS if any((s / f"after_{lvl}.jpg").exists() for s in scenes)]
    print(f"prah kontroly úprav flat_fill > {threshold}, scén {len(scenes)}\n")

    # {(scéna, úroveň): {rozlíšenie: flat_fill}}
    measured: dict = {}
    windows: dict = {}

    for max_side in resolutions:
        matcher = SceneMatcher(max_side=max_side)
        # Okno rovinnosti má zmysel v pixeloch ZMENŠENEJ snímky. Keby sa neťahalo
        # s rozlíšením, pri 1920 by pokrylo trikrát menší podiel snímky a porovnanie
        # by nebolo o rozlíšení, ale o veľkosti okna.
        window = max(7, int(round(25 * max_side / 640))) if scale_window else 25
        if window % 2 == 0:
            window += 1
        windows[max_side] = window

        for scene in scenes:
            before = scene / "before.jpg"
            for level in levels:
                after = scene / f"after_{level}.jpg"
                if not after.exists():
                    continue
                result = aligned_diff_ratio(matcher, before, after, flat_window=window)
                if result.available:
                    measured.setdefault((scene.name, level), {})[max_side] = result.flat_fill_ratio
        # LoFTR pri 1920 na 8 GB padá na pamäť a scéna potichu vypadne z výberu.
        # Cache čistíme medzi rozlíšeniami a neúplné scény odfiltrujeme nižšie.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Riadky počítané na rôznych podmnožinách sa porovnávať nesmú — to je tá istá
    # chyba ako pri `backend_engine` (38 z 55 scén spadlo, priemer sa aj tak vypísal).
    complete = {k: v for k, v in measured.items() if len(v) == len(resolutions)}
    dropped = len(measured) - len(complete)
    if dropped:
        print(f"VYRADENÝCH {dropped} meraní, ktoré neprešli všetkými rozlíšeniami "
              f"(na 8 GB LoFTR pri 1280+ padá na pamäť).")
        print(f"Porovnáva sa {len(complete) // max(1, len(levels))} scén spoločných pre všetky.\n")

    for max_side in resolutions:
        print(f"--- max_side {max_side}, okno {windows[max_side]} px ---")
        print(f"{'úroveň':<10} {'scén':>5} {'medián':>9} {'max':>7} {'zachytené':>13}")
        for level in levels:
            values = [v[max_side] for (_, lvl), v in complete.items() if lvl == level]
            if not values:
                continue
            caught = sum(1 for v in values if v > threshold)
            median = sorted(values)[len(values) // 2]
            print(f"{level:<10} {len(values):>5} {median:>9.3f} {max(values):>7.3f} "
                  f"{caught:>4}/{len(values)} ({caught / len(values):>3.0%})")
        print()

    print("Úroveň 3 (záplata z tej istej snímky) rovnú plochu z princípu nevytvorí, preto")
    print("ju flat_fill neuvidí pri žiadnom rozlíšení — je to hranica samotného príznaku,")
    print("nie nastavenia. Číslo z úrovne 1 sa nesmie zverejniť samo: opisuje útok,")
    print("ktorý nikto nepoužíva.")


def threshold_curve(out_root: Path, src_root: Path, limit: int) -> None:
    """Dá sa bránu kontroly úprav zachrániť znížením prahu — alebo nie.

    Meranie z 21.09.2026 ukázalo, že `flat_fill > 0.5` zachytí 0 z 20 realistických
    záplat. Prirodzená otázka: a čo nižší prah? Odpoveď má zmysel len spolu s cenou —
    koľko SKUTOČNÝCH upratovaní sa tým odmietne ako podvrh.

    Preto sa `flat_fill` počíta na dvoch populáciách naraz: na podvrhoch (úroveň `patch`,
    najťažšia) a na skutočných dvojiciach „pred/po“ z datasetu. Ďalej krivka: pre každý
    prah podiel zachytených podvrhov oproti podielu nesprávne odmietnutých upratovaní.
    """
    from launcher.scene_match import SceneMatcher
    from launcher.hybrid_signals import aligned_diff_ratio

    matcher = SceneMatcher()

    fakes: List[float] = []
    for scene in sorted(p for p in out_root.iterdir() if p.is_dir()):
        after = scene / "after_patch.jpg"
        if not after.exists():
            continue
        r = aligned_diff_ratio(matcher, scene / "before.jpg", after)
        if r.available:
            fakes.append(r.flat_fill_ratio)

    # Skutočné dvojice berieme tým istým vyhľadávačom ako zvyšok projektu:
    # `_collect_before_mask_pairs` vracia (pred, maska), tu treba (pred, po).
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))
    from extract_method_metrics import discover_pairs

    genuine: List[float] = []
    found, _ = discover_pairs(src_root)
    for entry in found[:limit]:
        try:
            r = aligned_diff_ratio(matcher, Path(entry["before_path"]), Path(entry["after_path"]))
        except Exception:
            continue
        if r.available:
            genuine.append(r.flat_fill_ratio)

    if not fakes or not genuine:
        print("málo údajov: podvrhov %d, skutočných dvojíc %d" % (len(fakes), len(genuine)))
        return

    print("podvrhov (patch): %d, skutočných upratovaní: %d" % (len(fakes), len(genuine)))
    print()
    print("%10s %18s %22s" % ("prah", "zachytené podvrhy", "nesprávne odmietnuté"))
    print("-" * 54)
    for thr in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
        caught = sum(1 for v in fakes if v > thr)
        false_rej = sum(1 for v in genuine if v > thr)
        print("%10.2f %8d (%3.0f%%) %13d (%3.0f%%)" % (
            thr, caught, 100 * caught / len(fakes),
            false_rej, 100 * false_rej / len(genuine)))
    print()
    print("Prah má zmysel znižovať, len ak podiel zachytených rastie rýchlejšie ako podiel")
    print("nesprávnych odmietnutí. Ak idú obe krivky spolu, príznak populácie neoddeľuje")
    print("a ladením prahu sa ochrana nezachráni — treba iný príznak.")


def measure_verdicts(out_root: Path, levels: List[str], out_json: Path) -> None:
    """Spustí PLNÝ hybrid na každom podvrhu a zaznamená výsledný verdikt aj signály.

    Prečo zvlášť od `measure`: to počíta len signál `flat_fill`, teda reakciu jednej
    ochrany. Či je systém oklamaný, rozhoduje výsledný verdikt, do ktorého vstupuje úbytok
    plochy, znečistenie aj CLIP. Podvrh, ktorý flat_fill nezachytil, môže neprejsť pre iné
    signály — a naopak. Do práce ide podiel podvrhov uznaných ako „upratané“: to je úspech
    útoku. Záznamy sa ukladajú priebežne, prerušený beh pokračuje.
    """
    import os
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "launcher"))
    from runners import create_runner
    from api.config import load_config
    from api.verdict import build_pair_verdict

    cfg = load_config()
    runner = create_runner("hybrid", device="cuda")
    scenes = sorted(p for p in out_root.iterdir() if p.is_dir())

    done: dict = {}
    if out_json.exists():
        for rec in json.loads(out_json.read_text(encoding="utf-8")):
            done[(rec["scene"], rec["level"])] = rec
    records = list(done.values())

    for i, scene in enumerate(scenes, 1):
        before = scene / "before.jpg"
        for level in levels:
            after = scene / f"after_{level}.jpg"
            if not after.exists() or (scene.name, level) in done:
                continue
            rec = {"scene": scene.name, "level": level}
            t0 = time.time()
            try:
                result = runner.analyze(before, after)
                rec.update(verdict=build_pair_verdict(result, cfg, pair_index=0).verdict,
                           score=float(result.metrics.get("cleanup_score", float("nan"))),
                           signals=getattr(runner, "last_signals", None),
                           seconds=round(time.time() - t0, 1))
                # Artefakty detektora (masky v plnom rozlíšení) tu netreba, zaberajú miesto.
                if getattr(result, "preview_image_path", None):
                    shutil.rmtree(Path(result.preview_image_path).parent, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                rec["verdict"] = "error:%s" % type(exc).__name__
            records.append(rec)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  [%d/%d] %s" % (i, len(scenes), scene.name), flush=True)

    report_verdicts(records, levels)


def report_verdicts(records: list, levels: List[str]) -> None:
    per_level: dict[str, list[str]] = {lvl: [] for lvl in levels}
    for rec in records:
        if rec["level"] in per_level:
            per_level[rec["level"]].append(rec["verdict"])
    print()
    print("%-10s %6s %12s %14s %14s" % ("úroveň", "scén", "„upratané“", "„čiastočne“", "„neupratané“"))
    print("-" * 62)
    for level in levels:
        v = per_level[level]
        if not v:
            continue
        cleaned = sum(1 for x in v if x == "cleaned")
        partial = sum(1 for x in v if x == "partially_cleaned")
        not_cl = sum(1 for x in v if x == "not_cleaned")
        print("%-10s %6d %7d (%3.0f%%) %9d (%3.0f%%) %9d (%3.0f%%)" % (
            level, len(v), cleaned, 100 * cleaned / len(v),
            partial, 100 * partial / len(v), not_cl, 100 * not_cl / len(v)))
    print()
    print("„upratané“ na podvrhu = útok uspel. Toto číslo je poctivá miera ochrany;")
    print("podiel zásahov flat_fill (výstup --measure) opisuje len jednu z brán.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--out", type=Path, default=Path("datasets/attacks"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--add-levels", type=Path, default=None,
                        help="doplniť úrovne mosaic/alpha50/alpha80/scribble do existujúceho súboru")
    parser.add_argument("--force", action="store_true", help="pri --add-levels prepísať existujúce súbory")
    parser.add_argument("--threshold-curve", type=Path, default=None,
                        help="krivka „zachytené podvrhy verzus nesprávne odmietnutia“ podľa prahu flat_fill")
    parser.add_argument("--measure-verdicts", type=Path, default=None,
                        help="spustiť plný hybrid na podvrhoch a ukázať výsledné verdikty")
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS),
                        help="úrovne pre --measure-verdicts")
    parser.add_argument("--verdicts-out", type=Path, default=DEFAULT_VERDICTS_OUT,
                        help="JSON so záznamami --measure-verdicts (priebežne dopĺňaný)")
    parser.add_argument("--measure", type=Path, default=None,
                        help="Len zmerať flat_fill na už zostavenom súbore.")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[640],
                        help="max_side zarovnania; 640 ako v produkcii.")
    parser.add_argument("--fixed-window", action="store_true",
                        help="Neškálovať okno rovinnosti spolu s rozlíšením.")
    args = parser.parse_args()

    if args.add_levels:
        for key, value in add_levels(args.add_levels, args.seed, args.force).items():
            print(f"{key}: {value}")
        return

    if args.threshold_curve:
        threshold_curve(args.threshold_curve, args.src_root, args.limit)
        return

    if args.measure_verdicts:
        measure_verdicts(args.measure_verdicts, args.levels, args.verdicts_out)
        return

    if args.measure:
        measure(args.measure, args.resolutions, not args.fixed_window)
        return

    stats = build(args.src_root, args.out, args.limit, args.seed)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"\nďalej: python tools/build_tamper_attacks.py --measure {args.out}")


if __name__ == "__main__":
    main()
