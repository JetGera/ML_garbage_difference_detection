"""Syntetické scény z existujúcich fotiek: banka inštancií + vlepenie do čistých záberov.

Prečo takto a nie opačne
------------------------
Pôvodný nápad bol vyrábať „čiastočne upratané“ snímky tak, že sa z „pred“ odstráni k %
odpadu a na jeho miesto sa podloží pozadie z parného „po“. **Zmerané: nefunguje.** Dvojice
sú snímané z ruky, kamera sa medzi zábermi posunie o 7–25 % kadru, a jedna globálna
homografia zaregistruje len jednu rovinu. Po warpe ostáva paralaxa s mediánom 2–35 px
a chvostom do ~440 px v natívnom rozlíšení, k tomu rozdiel jasu pozadia až ±23 úrovne.
Šev by bol viditeľný a YOLO by sa naučila práve ten.

Opačný smer žiadne zarovnanie nepotrebuje: inštancie sa vyrežú z „pred“ podľa ručnej masky
a vlepia do snímky „po“, ktorá je overene čistá, z tej istej kamery a tej istej scény.
457 inštancií × 64 čistých podkladov dáva tisíce dlaždíc s presne známou maskou — bez
jedinej novej fotografie.

Výstup
------
Každá syntetická scéna je bežný priečinok scény (`before.png` + `mask.png`), takže
`build_custom_yolo_dataset.py --tiles --extra-src-root <...>` ju spracuje bez úprav.
Meno `synth__<origin>__<nnn>` nesie pôvodnú scénu, podľa ktorej sa robí rozdelenie —
inak by inštancie z tréningovej scény skončili vo validácii.

Použitie
--------
    python tools/build_synthetic_scenes.py extract --out datasets/synthetic/bank
    python tools/build_synthetic_scenes.py compose --bank datasets/synthetic/bank \
        --out datasets/synthetic/scenes --count 200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_custom_yolo_dataset import (  # noqa: E402
    SYNTHETIC_SCENE_PREFIX,
    _collect_before_mask_pairs,
    _deterministic_split,
    _is_real_after_image,
    _list_images,
    _load_pair,
)

DEFAULT_SRC_ROOT = Path(__file__).resolve().parents[2] / "Dataset" / "!masks_for_training"
MIN_INSTANCE_AREA = 200
# Nad týmto podielom plochy kadru ide o „navál“, nie o samostatný predmet — vlepovať
# ho inam nedáva zmysel, tvar aj tieň sú viazané na pôvodnú scénu.
MAX_INSTANCE_AREA_FRACTION = 0.08


@dataclass
class InstanceMeta:
    """Čo o inštancii treba vedieť, aby sa dala vlepiť s rozumnou mierkou."""
    instance_id: str
    origin_scene: str
    area_px: int
    width: int
    height: int
    # Relatívne voči zdrojovej snímke — mierka sa prenáša cez ne, nie cez pixely.
    height_fraction: float
    center_y_fraction: float
    source_height: int
    source_width: int


def _feather_alpha(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Mäkký okraj. Tvrdá binárna hranica je artefakt, ktorý sa detektor naučí rýchlejšie
    než samotný odpad."""
    alpha = (mask > 0).astype(np.float32)
    if radius > 0:
        k = radius * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    return np.clip(alpha, 0.0, 1.0)


def extract_bank(src_root: Path, out_dir: Path, min_area: int, seed: int) -> List[InstanceMeta]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(exist_ok=True)

    metas: List[InstanceMeta] = []
    folders = sorted((p for p in src_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold())

    for folder in folders:
        for before_path, mask_path in _collect_before_mask_pairs(folder):
            image, mask = _load_pair(before_path, mask_path)
            if image is None or mask is None:
                continue
            src_h, src_w = image.shape[:2]
            frame_area = float(src_h * src_w)

            count, labels, stats, centroids = cv2.connectedComponentsWithStats(
                (mask > 0).astype(np.uint8), connectivity=8
            )
            for label in range(1, count):
                x, y, w, h, area = stats[label]
                if area < min_area or area / frame_area > MAX_INSTANCE_AREA_FRACTION:
                    continue

                component = (labels[y:y + h, x:x + w] == label).astype(np.uint8) * 255
                patch = image[y:y + h, x:x + w]
                alpha = _feather_alpha(component)

                rgba = np.dstack([patch.astype(np.float32), alpha * 255.0]).astype(np.uint8)
                instance_id = f"{folder.name}__{before_path.stem}__{label:03d}".replace(" ", "_")
                cv2.imwrite(str(crops_dir / f"{instance_id}.png"), rgba)

                metas.append(InstanceMeta(
                    instance_id=instance_id,
                    origin_scene=folder.name,
                    area_px=int(area),
                    width=int(w),
                    height=int(h),
                    height_fraction=float(h) / src_h,
                    center_y_fraction=float(centroids[label][1]) / src_h,
                    source_height=int(src_h),
                    source_width=int(src_w),
                ))

    (out_dir / "instances.json").write_text(
        json.dumps([asdict(m) for m in metas], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metas


DEFAULT_GROUND_BAND = (0.55, 0.97)


def _ground_band(folder: Path) -> Tuple[float, float]:
    """Pás riadkov kadru, kde v tejto scéne naozaj leží zem.

    Prvá verzia vlepovala inštancie na riadok, ktorý mali v zdrojovej snímke. To je
    nesprávne: každý podklad má horizont inde, a na kontaktnom liste bolo vidieť odpad
    v korunách stromov a na stenách. Riadkový pás sa preto berie z **ručnej masky tej istej
    scény**: odpad v snímke „pred“ ležal na zemi, a keďže „pred“ a „po“ sú ten istý záber
    z takmer rovnakého miesta, jeho rozsah riadkov je priamy dôkaz o tom, kde je zem.
    Presné zarovnanie na to netreba — stačí pás.

    Scény bez masky (53–66) padnú na spodnú polovicu kadru.
    """
    lo_values, hi_values = [], []
    for before_path, mask_path in _collect_before_mask_pairs(folder):
        image, mask = _load_pair(before_path, mask_path)
        if mask is None:
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size == 0:
            continue
        height = mask.shape[0]
        lo_values.append(rows[0] / height)
        hi_values.append(rows[-1] / height)

    if not lo_values:
        return DEFAULT_GROUND_BAND
    # Mierne rozšírenie pásu: odpad nepokrýval celú zem, len jej časť.
    lo = max(0.0, min(lo_values) - 0.05)
    hi = min(0.99, max(hi_values) + 0.05)
    if hi - lo < 0.15:
        hi = min(0.99, lo + 0.15)
    return lo, hi


def _collect_clean_plates(
    src_root: Path, train_ratio: float, val_ratio: float
) -> List[Tuple[str, Path, Tuple[float, float]]]:
    """Snímky „po“ z tréningových scén — overene čisté podklady, aj s pásom zeme.

    Z val/test scén sa nesmú brať: syntetika z nich by priniesla ich pozadie do tréningu.
    """
    plates: List[Tuple[str, Path, Tuple[float, float]]] = []
    for folder in sorted((p for p in src_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
        if _deterministic_split(folder.name, train_ratio, val_ratio) != "train":
            continue
        band = _ground_band(folder)
        for image_path in sorted(_list_images(folder), key=lambda p: p.name.casefold()):
            if _is_real_after_image(image_path):
                plates.append((folder.name, image_path, band))
    return plates


def _match_photometry(patch: np.ndarray, ring: np.ndarray, strength: float) -> np.ndarray:
    """Priblíži farebnosť inštancie k okoliu miesta vlepenia (Lab, mean/std).

    `strength` drží korekciu na uzde: pri 1.0 by sa svetlá fľaša na tmavom asfalte
    prefarbila na tmavú a prestala byť odpadom.
    """
    if ring.size == 0 or strength <= 0:
        return patch

    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_lab = cv2.cvtColor(ring, cv2.COLOR_BGR2LAB).astype(np.float32)

    out = patch_lab.copy()
    for channel in range(3):
        p_mean, p_std = patch_lab[..., channel].mean(), patch_lab[..., channel].std() + 1e-6
        r_mean, r_std = ring_lab[..., channel].mean(), ring_lab[..., channel].std() + 1e-6
        shifted = (patch_lab[..., channel] - p_mean) * (r_std / p_std) + r_mean
        out[..., channel] = patch_lab[..., channel] * (1 - strength) + shifted * strength

    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _paste(
    canvas: np.ndarray,
    mask_canvas: np.ndarray,
    rgba: np.ndarray,
    top_left: Tuple[int, int],
    photometric_strength: float,
    shadow: bool,
) -> None:
    y0, x0 = top_left
    h, w = rgba.shape[:2]
    y1, x1 = y0 + h, x0 + w

    patch = rgba[..., :3].astype(np.uint8)
    alpha = (rgba[..., 3].astype(np.float32) / 255.0)[..., None]

    # Prstenec okolo miesta vlepenia — referencia pre farebné zladenie.
    pad = max(4, min(h, w) // 4)
    ry0, rx0 = max(0, y0 - pad), max(0, x0 - pad)
    ry1, rx1 = min(canvas.shape[0], y1 + pad), min(canvas.shape[1], x1 + pad)
    ring = canvas[ry0:ry1, rx0:rx1]
    patch = _match_photometry(patch, ring, photometric_strength)

    region = canvas[y0:y1, x0:x1]

    if shadow:
        # Mäkký tmavý ovál pod predmetom. Bez neho objekty „levitujú“ a rozdiel
        # oproti reálnym snímkam je viditeľný na prvý pohľad.
        shadow_alpha = cv2.GaussianBlur(alpha[..., 0], (0, 0), sigmaX=max(2.0, w / 12.0))
        offset = max(1, h // 12)
        sy0, sy1 = min(canvas.shape[0], y0 + offset), min(canvas.shape[0], y1 + offset)
        shadow_region = canvas[sy0:sy1, x0:x1]
        usable = shadow_alpha[: shadow_region.shape[0], : shadow_region.shape[1]][..., None]
        canvas[sy0:sy1, x0:x1] = (shadow_region.astype(np.float32) * (1 - 0.35 * usable)).astype(np.uint8)
        region = canvas[y0:y1, x0:x1]

    canvas[y0:y1, x0:x1] = (region.astype(np.float32) * (1 - alpha) + patch.astype(np.float32) * alpha).astype(np.uint8)
    # Maska je binárna: do ground truth patrí telo objektu, nie jeho rozmazaný okraj.
    mask_canvas[y0:y1, x0:x1][rgba[..., 3] > 127] = 255


def compose(
    bank_dir: Path,
    out_root: Path,
    src_root: Path,
    count: int,
    min_instances: int,
    max_instances: int,
    train_ratio: float,
    val_ratio: float,
    photometric_strength: float,
    shadow: bool,
    seed: int,
) -> dict:
    metas = [InstanceMeta(**m) for m in json.loads((bank_dir / "instances.json").read_text(encoding="utf-8"))]
    if not metas:
        raise RuntimeError("Banka inštancií je prázdna — spustite najprv `extract`.")

    plates = _collect_clean_plates(src_root, train_ratio, val_ratio)
    if not plates:
        raise RuntimeError("Nenašiel sa ani jeden čistý podklad „po“ v tréningových scénach.")

    rng = random.Random(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    stats = {"scenes": 0, "instances_pasted": 0, "skipped_no_fit": 0, "plates": len(plates),
             "bank_size": len(metas)}

    for index in range(count):
        origin_scene, plate_path, ground_band = plates[index % len(plates)]
        plate = cv2.imread(str(plate_path), cv2.IMREAD_COLOR)
        if plate is None:
            continue
        canvas = plate.copy()
        dst_h, dst_w = canvas.shape[:2]
        mask_canvas = np.zeros((dst_h, dst_w), dtype=np.uint8)

        n_instances = rng.randint(min_instances, max_instances)
        pasted = 0
        for _ in range(n_instances):
            meta = rng.choice(metas)
            crop = cv2.imread(str(bank_dir / "crops" / f"{meta.instance_id}.png"), cv2.IMREAD_UNCHANGED)
            if crop is None or crop.shape[2] != 4:
                continue

            band_lo, band_hi = ground_band
            target_cy = rng.uniform(band_lo, band_hi)

            # Perspektíva: predmet pri dolnom okraji je bližšie, teda zdanlivo väčší.
            # Bez toho sa na kontaktnom liste objavila fľaša v „ďalekej“ časti kadru
            # v blízkej veľkosti. Zdrojová zdanlivá veľkosť sa najprv odnormuje podľa
            # riadku, na ktorom inštancia pôvodne ležala, a potom sa uplatní riadok cieľový.
            def _perspective(y_fraction: float) -> float:
                return 0.45 + 0.80 * float(np.clip(y_fraction, 0.0, 1.0))

            scale_by_row = _perspective(target_cy) / _perspective(meta.center_y_fraction)
            target_h = meta.height_fraction * dst_h * scale_by_row * rng.uniform(0.85, 1.2)
            target_h = min(target_h, 0.35 * dst_h)
            scale = target_h / max(1, crop.shape[0])
            new_w, new_h = int(crop.shape[1] * scale), int(target_h)
            if new_w < 8 or new_h < 8 or new_w >= dst_w or new_h >= dst_h:
                stats["skipped_no_fit"] += 1
                continue
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5:
                crop = cv2.flip(crop, 1)

            # Riadok sa losuje z pásu zeme TOHTO podkladu (vyššie), nie z pôvodnej scény
            # inštancie. Inak odpad pristane v korune stromu alebo na stene.
            y0 = int(np.clip(target_cy * dst_h - new_h / 2, 0, dst_h - new_h))
            x0 = rng.randint(0, dst_w - new_w)

            _paste(canvas, mask_canvas, crop, (y0, x0), photometric_strength, shadow)
            pasted += 1

        if pasted == 0:
            continue

        scene_dir = out_root / f"{SYNTHETIC_SCENE_PREFIX}{origin_scene}__{index:04d}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        # `before` ako JPEG: 12Mpx PNG by pri stovkách scén znamenalo gigabajty, a tréning
        # aj tak beží na dlaždiciach ukladaných do JPEG. Maska musí ostať bezstratová.
        cv2.imwrite(str(scene_dir / "before.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(scene_dir / "mask.png"), mask_canvas)
        stats["scenes"] += 1
        stats["instances_pasted"] += pasted

    (out_root / "_synthesis_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def contact_sheet(scenes_root: Path, out_path: Path, limit: int, cell: int, raw: bool = False) -> int:
    """Kontaktný list na očnú kontrolu. Syntetika, ktorú si človek nepozrie, je riziko:
    artefakt vlepenia sa detektor naučí rýchlejšie než odpad."""
    scene_dirs = sorted(p for p in scenes_root.iterdir() if p.is_dir())[:limit]
    if not scene_dirs:
        return 0

    tiles = []
    for scene_dir in scene_dirs:
        before = next((p for p in (scene_dir / "before.jpg", scene_dir / "before.png") if p.exists()), None)
        if before is None:
            continue
        image = cv2.imread(str(before), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(scene_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        if mask is not None and not raw:
            overlay = image.copy()
            overlay[mask > 0] = (0, 0, 255)
            image = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
        tiles.append(cv2.resize(image, (cell, cell), interpolation=cv2.INTER_AREA))

    if not tiles:
        return 0

    cols = int(np.ceil(np.sqrt(len(tiles))))
    rows = int(np.ceil(len(tiles) / cols))
    sheet = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return len(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Vyreže inštancie odpadu do banky.")
    p_extract.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    p_extract.add_argument("--out", type=Path, required=True)
    p_extract.add_argument("--min-area", type=int, default=MIN_INSTANCE_AREA)
    p_extract.add_argument("--seed", type=int, default=0)

    p_compose = sub.add_parser("compose", help="Vlepí inštancie do čistých záberov „po“.")
    p_compose.add_argument("--bank", type=Path, required=True)
    p_compose.add_argument("--out", type=Path, required=True)
    p_compose.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    p_compose.add_argument("--count", type=int, default=200)
    p_compose.add_argument("--min-instances", type=int, default=3)
    p_compose.add_argument("--max-instances", type=int, default=12)
    p_compose.add_argument("--train", type=float, default=0.8)
    p_compose.add_argument("--val", type=float, default=0.2)
    p_compose.add_argument("--photometric", type=float, default=0.35,
                           help="Sila farebného zladenia s okolím (0 = žiadne, 1 = úplné).")
    p_compose.add_argument("--no-shadow", action="store_true")
    p_compose.add_argument("--seed", type=int, default=0)

    p_sheet = sub.add_parser("sheet", help="Kontaktný list na očnú kontrolu.")
    p_sheet.add_argument("--scenes", type=Path, required=True)
    p_sheet.add_argument("--out", type=Path, required=True)
    p_sheet.add_argument("--limit", type=int, default=36)
    p_sheet.add_argument("--cell", type=int, default=320)
    p_sheet.add_argument("--raw", action="store_true",
                         help="Bez červeného prekrytia masky — na posúdenie realistickosti vlepenia.")

    args = parser.parse_args()

    if args.command == "extract":
        metas = extract_bank(args.src_root, args.out, args.min_area, args.seed)
        by_scene: dict[str, int] = {}
        for meta in metas:
            by_scene[meta.origin_scene] = by_scene.get(meta.origin_scene, 0) + 1
        areas = sorted(m.area_px for m in metas)
        print(f"inštancií: {len(metas)} zo {len(by_scene)} scén")
        if areas:
            print(f"plocha px: medián {areas[len(areas) // 2]}, "
                  f"p10 {areas[len(areas) // 10]}, p90 {areas[len(areas) * 9 // 10]}")
        print(f"banka: {args.out}")

    elif args.command == "compose":
        stats = compose(
            bank_dir=args.bank,
            out_root=args.out,
            src_root=args.src_root,
            count=args.count,
            min_instances=args.min_instances,
            max_instances=args.max_instances,
            train_ratio=args.train,
            val_ratio=args.val,
            photometric_strength=args.photometric,
            shadow=not args.no_shadow,
            seed=args.seed,
        )
        for key, value in stats.items():
            print(f"{key}: {value}")

    elif args.command == "sheet":
        written = contact_sheet(args.scenes, args.out, args.limit, args.cell, args.raw)
        print(f"na liste {written} scén -> {args.out}")


if __name__ == "__main__":
    main()
