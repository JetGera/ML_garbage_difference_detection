"""Build a YOLO26-seg dataset from custom before/mask pairs.

Expected source structure:
  <src_root>/<folder>/before.png|jpg
  <src_root>/<folder>/Mask.png|mask_to_edit.png|mask (n).png|jpg

The script matches before images with mask files and converts masks into YOLO
segmentation labels (single class "trash").
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

DEFAULT_SRC_ROOT = Path(r"C:/Coding/DP/AI/Dataset/!masks_for_training")
DEFAULT_OUT_ROOT = Path(__file__).resolve().parent.parent / "datasets" / "custom" / "masks_for_training_yolo"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_HINTS = ("mask", "masks", "mask_to_edit")


_TRAILING_NUMBER_RE = re.compile(r"^(?P<prefix>.*?)[\s_\-]*(?P<num>\d+)$")


def _parse_numbered_name(path: Path) -> Tuple[str, str | None]:
    """Rozparsuje 'before (1).jpg' a 'before 1.jpg' na ('before', '1').

    Zátvorkovú formu v datasete nepoužíva žiadny súbor — skutočné názvy sú
    'before 1.JPG' / 'mask 1.png'. Kým sa parsovala iba zátvorková, kľúč bol vždy
    None, slovník párov sa prepisoval a z priečinkov s dvoma pármi
    (43, 44, 45) sa bral jeden. Parsovanie koncového čísla vracia tieto tri páry.
    """
    stem = path.stem.lower()
    if "(" in stem and ")" in stem:
        prefix = stem.split("(")[0].strip()
        num = stem.split("(")[1].split(")")[0].strip()
        return prefix, num if num.isdigit() else None
    match = _TRAILING_NUMBER_RE.match(stem)
    if match and match.group("prefix"):
        return match.group("prefix").strip(), match.group("num")
    return stem, None


def _list_images(folder: Path) -> List[Path]:
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


def _is_before_image(path: Path) -> bool:
    prefix, _ = _parse_numbered_name(path)
    return prefix.startswith("before")


def _is_mask_image(path: Path) -> bool:
    prefix, _ = _parse_numbered_name(path)
    if prefix.startswith("mask"):
        return True
    stem = path.stem.casefold()
    return any(hint in stem for hint in MASK_HINTS)


def _select_mask_file(images: List[Path], before_path: Path) -> Path | None:
    mask_candidates = [img for img in images if img != before_path and _is_mask_image(img)]
    if not mask_candidates:
        return None
    mask_candidates.sort(
        key=lambda path: (
            0 if path.stem.casefold() in {"mask", "masks"} else 1,
            path.name.casefold(),
        )
    )
    return mask_candidates[0]


SYNTHETIC_SCENE_PREFIX = "synth__"
_SYNTHETIC_SCENE_RE = re.compile(rf"^{SYNTHETIC_SCENE_PREFIX}(?P<origin>.+?)__\d+$")


def _split_source_key(folder_name: str) -> Tuple[str, bool]:
    """Vráti (kľúč pre rozdelenie, je_syntetická).

    Syntetická scéna `synth__33__007` vznikla z inštancií scény `33`, takže sa **musí**
    rozdeliť podľa nej, nie podľa vlastného mena. Inak by objekty z tréningovej scény
    skončili vo validácii a metrika by merala samu seba.
    """
    match = _SYNTHETIC_SCENE_RE.match(folder_name)
    if match:
        return match.group("origin"), True
    return folder_name, False


def _deterministic_split(key: str, train_ratio: float, val_ratio: float) -> str:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < train_ratio:
        return "train"
    if bucket < train_ratio + val_ratio:
        return "val"
    return "test"


def _scene_split(folder_name: str, train_ratio: float, val_ratio: float) -> Tuple[str, bool]:
    """Rozdelenie scény so zohľadnením syntetiky. Vracia (split, je_syntetická)."""
    split_key, is_synthetic = _split_source_key(folder_name)
    return _deterministic_split(split_key, train_ratio, val_ratio), is_synthetic


def _mask_to_polygons(mask: np.ndarray, min_area: int) -> List[List[Tuple[float, float]]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[Tuple[float, float]]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        points = contour.squeeze(axis=1)
        if points.ndim != 2 or points.shape[0] < 3:
            continue
        polygons.append([(float(x), float(y)) for x, y in points])
    return polygons


def _write_label(label_path: Path, polygons: List[List[Tuple[float, float]]], width: int, height: int) -> None:
    lines: List[str] = []
    for poly in polygons:
        coords: List[str] = []
        for x, y in poly:
            coords.append(f"{x / width:.6f}")
            coords.append(f"{y / height:.6f}")
        if coords:
            lines.append("0 " + " ".join(coords))
    label_path.write_text("\n".join(lines), encoding="utf-8")


def _should_exclude_folder(folder: Path, exclude_dirs: set[str]) -> bool:
    return folder.name.casefold() in exclude_dirs


def _is_real_after_image(path: Path) -> bool:
    stem = path.stem.casefold()
    if "after" not in stem:
        return False
    return "ai" not in stem.replace("after", "")  # skip AI-inpainted afters


def add_after_negatives(
    src_root: Path,
    out_root: Path,
    max_count: int,
    exclude_dirs: set[str],
    train_ratio: float,
    val_ratio: float,
) -> int:
    """Copy clean 'after' photos as background-only training images (empty labels).

    Backgrounds teach the model that gravel/rocks/pavement are not trash.
    Only uses folders whose before images all fall in the train split, so
    val/test scenes never leak into training.
    """
    folders = sorted(
        (p for p in src_root.iterdir() if p.is_dir() and not _should_exclude_folder(p, exclude_dirs)),
        key=lambda path: path.name.casefold(),
    )
    written = 0
    for folder in folders:
        if written >= max_count:
            break
        images = _list_images(folder)
        befores = [p for p in images if _is_before_image(p)]
        if not befores:
            continue
        splits = {
            _deterministic_split(f"{folder.name}_{b.name}", train_ratio, val_ratio)
            for b in befores
        }
        if splits != {"train"}:
            continue
        afters = sorted(
            (p for p in images if _is_real_after_image(p)),
            key=lambda p: p.name.casefold(),
        )
        if not afters:
            continue
        after_path = afters[0]
        image = cv2.imread(str(after_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image_id = f"{folder.name}__{after_path.stem}__neg"
        img_out = out_root / "images" / "train" / f"{image_id}{after_path.suffix.lower()}"
        label_out = out_root / "labels" / "train" / f"{image_id}.txt"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_out), image)
        label_out.write_text("", encoding="utf-8")
        written += 1
    print(f"Background (after) negatives written: {written}")
    return written



# ---------------------------------------------------------------------------
# Tiling (úloha P1): rezanie na rovnakú mierku, v akej pracuje inferencia.
#
# Prečo: tréning dostával celé snímky (3024x4032 -> zmenšenie na imgsz=1280,
# objekty sa zmenšia trojnásobne), kým inferencia reže tú istú fotku na dlaždice 1280 v
# natívnom rozlíšení. Model sa učil na malom, ale pracoval na veľkom:
# 13 z 23 netrafení hybridu (57 %) -- scény s conf=0.00 na fotke "pred".
#
# Mriežka MUSÍ zodpovedať inference.py::_build_tile_starts, inak
# nesúlad zostane. Každá úprava tam je úpravou aj tu.
# ---------------------------------------------------------------------------

TILE_SIZE_DEFAULT = 1280
TILE_OVERLAP_DEFAULT = 0.30


def _tile_starts(size: int, tile_size: int, stride: int) -> List[int]:
    """Kópia inference.py::_build_tile_starts. Posledná dlaždica je pritlačená k okraju."""
    if size <= tile_size:
        return [0]
    starts = list(range(0, max(1, size - tile_size + 1), max(1, stride)))
    last = max(0, size - tile_size)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _iter_tiles(height: int, width: int, tile_size: int, overlap_ratio: float):
    """Vracia (y0, x0, y1, x1) v rovnakom poradí ako inferencia."""
    overlap_px = max(0, int(tile_size * overlap_ratio))
    stride = max(32, tile_size - overlap_px)
    for y0 in _tile_starts(height, tile_size, stride):
        for x0 in _tile_starts(width, tile_size, stride):
            yield y0, x0, min(height, y0 + tile_size), min(width, x0 + tile_size)


def _pad_to_square(img: np.ndarray, tile_size: int) -> np.ndarray:
    """Doplní nulami na tile_size x tile_size, ako inference.py pred batchom."""
    th, tw = img.shape[:2]
    if th == tile_size and tw == tile_size:
        return img
    shape = (tile_size, tile_size, img.shape[2]) if img.ndim == 3 else (tile_size, tile_size)
    out = np.zeros(shape, dtype=img.dtype)
    out[:th, :tw] = img
    return out


def _keep_empty_tile(key: str, ratio: float) -> bool:
    """Deterministický výber prázdnych dlaždíc: rovnaká množina pri každom spustení."""
    if ratio >= 1.0:
        return True
    if ratio <= 0.0:
        return False
    digest = hashlib.md5(("empty_" + key).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) / 0xFFFFFFFF) < ratio


def _load_pair(before_path: Path, mask_path: Path):
    image = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    if image is None:
        return None, None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None, None
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return image, (mask > 0).astype(np.uint8) * 255


def _collect_before_mask_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    """Páry (before, mask) v priečinku-scéne; logika priraďovania ako v build_dataset."""
    images = _list_images(folder)
    if not images:
        return []
    befores = {}
    masks = {}
    for img in images:
        prefix, num = _parse_numbered_name(img)
        if _is_before_image(img):
            befores[num] = img
        elif _is_mask_image(img):
            masks[num] = img
    pairs = []
    for num, before_path in befores.items():
        mask_path = masks.get(num)
        if mask_path is None:
            if num is None and len(masks) == 1:
                mask_path = next(iter(masks.values()))
            else:
                mask_path = _select_mask_file(images, before_path)
        if mask_path is not None:
            pairs.append((before_path, mask_path))
    return pairs


def build_tiled_dataset(
    src_root: Path,
    out_root: Path,
    train_ratio: float,
    val_ratio: float,
    min_area: int,
    tile_size: int,
    tile_overlap: float,
    empty_ratio: float,
    after_negatives: int,
    pad_tiles: bool,
    jpeg_quality: int,
    dry_run: bool,
    exclude_dirs: set,
    include_full_frames: bool = False,
    full_frame_negatives: int = 0,
    extra_src_roots: List[Path] | None = None,
) -> None:
    """Reže scény na dlaždice; masky sa režú synchrónne s obrázkom.

    Split sa robí PODĽA SCÉNY, nie podľa dlaždice: susedné dlaždice sa prekrývajú o 30 %,
    a ich rozdelenie medzi train a val by bolo únikom. Z rovnakého dôvodu v režime
    include_full_frames dostane celá snímka scény TEN ISTÝ split ako jej dlaždice:
    inak by sa objekty z train dlaždíc dostali do val celou snímkou.

    include_full_frames vracia kontext scény, ktorý sa na dlaždici stráca
    (dlaždica 1280 je ~1/15 snímky). Zmerané 7. septembra 2026: čisté dlaždice dávajú
    IoU 0.296 oproti 0.383 pri celých snímkach, a dlaždice s negatívmi 0.469.
    Zmes má dať mierku z dlaždíc a kontext z celých snímok.
    """
    # Syntetické scény žijú v samostatnom koreni, nie v `!masks_for_training` — ten
    # číta aj `discover_pairs()` pre evaluáciu, a primiešať tam syntetiku by znamenalo
    # merať sa na vlastnom výmysle.
    roots = [src_root, *(extra_src_roots or [])]
    folders = sorted(
        (
            p
            for root in roots
            if root.exists()
            for p in root.iterdir()
            if p.is_dir() and not _should_exclude_folder(p, exclude_dirs)
        ),
        key=lambda path: path.name.casefold(),
    )
    if not folders:
        raise RuntimeError("No folders found in " + ", ".join(str(r) for r in roots))

    stats = {
        "scenes": 0, "tiles_total": 0, "tiles_with_trash": 0,
        "tiles_empty_seen": 0, "tiles_empty_kept": 0,
        "tiles_after_neg": 0, "skipped_pairs": 0,
        "per_split": {"train": 0, "val": 0, "test": 0},
    }

    def _write_tile(image_tile, polygons, image_id, split, tw, th):
        if dry_run:
            return
        img_out = out_root / "images" / split / (image_id + ".jpg")
        label_out = out_root / "labels" / split / (image_id + ".txt")
        img_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_out), image_tile, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        _write_label(label_out, polygons, tw, th)

    for folder in folders:
        pairs = _collect_before_mask_pairs(folder)
        if not pairs:
            continue
        split, is_synthetic = _scene_split(folder.name, train_ratio, val_ratio)
        if is_synthetic and split != "train":
            # Syntetika z val/test scény sa zahadzuje celá: validácia musí zostať
            # výlučne na reálnych snímkach, inak nie je s čím porovnávať.
            stats["synthetic_skipped_scenes"] = stats.get("synthetic_skipped_scenes", 0) + 1
            continue
        if is_synthetic:
            stats["synthetic_scenes"] = stats.get("synthetic_scenes", 0) + 1
        stats["scenes"] += 1

        for before_path, mask_path in pairs:
            image, mask = _load_pair(before_path, mask_path)
            if image is None:
                stats["skipped_pairs"] += 1
                continue
            height, width = image.shape[:2]

            for y0, x0, y1, x1 in _iter_tiles(height, width, tile_size, tile_overlap):
                stats["tiles_total"] += 1
                mask_tile = mask[y0:y1, x0:x1]
                polygons = _mask_to_polygons(mask_tile, min_area=min_area)
                tile_key = folder.name + "__" + before_path.stem + "__y%d_x%d" % (y0, x0)

                if not polygons:
                    stats["tiles_empty_seen"] += 1
                    if not _keep_empty_tile(tile_key, empty_ratio):
                        continue
                    stats["tiles_empty_kept"] += 1
                else:
                    stats["tiles_with_trash"] += 1

                image_tile = image[y0:y1, x0:x1]
                out_h, out_w = image_tile.shape[:2]
                if pad_tiles:
                    image_tile = _pad_to_square(image_tile, tile_size)
                    out_h = out_w = tile_size
                _write_tile(image_tile, polygons, tile_key, split, out_w, out_h)
                stats["per_split"][split] += 1

    # Celé snímky: rovnaký split ako dlaždice tejto scény (kľúč = folder.name).
    if include_full_frames:
        for folder in folders:
            split, is_synthetic = _scene_split(folder.name, train_ratio, val_ratio)
            if is_synthetic and split != "train":
                continue
            for before_path, mask_path in _collect_before_mask_pairs(folder):
                image, mask = _load_pair(before_path, mask_path)
                if image is None:
                    continue
                polygons = _mask_to_polygons(mask, min_area=min_area)
                if not polygons:
                    continue
                h, w = image.shape[:2]
                key = folder.name + "__" + before_path.stem + "__full"
                _write_tile(image, polygons, key, split, w, h)
                stats["full_frames"] = stats.get("full_frames", 0) + 1
                stats["per_split"][split] += 1

    # Celé snímky "po" ako negatívy — kontext celej čistej scény.
    if include_full_frames and full_frame_negatives > 0:
        written_ff = 0
        for folder in folders:
            if written_ff >= full_frame_negatives:
                break
            if _scene_split(folder.name, train_ratio, val_ratio)[0] != "train":
                continue
            afters = sorted(
                (p for p in _list_images(folder) if _is_real_after_image(p)),
                key=lambda p: p.name.casefold(),
            )
            if not afters:
                continue
            image = cv2.imread(str(afters[0]), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]
            key = folder.name + "__" + afters[0].stem + "__full__neg"
            _write_tile(image, [], key, "train", w, h)
            written_ff += 1
            stats["per_split"]["train"] += 1
        stats["full_frame_neg"] = written_ff

    # Negatívy z fotiek "po": overené čisté verzie tých istých scén.
    # Priamy liek na falošné veľké plochy na štrku a asfalte.
    if after_negatives > 0:
        written = 0
        for folder in folders:
            if written >= after_negatives:
                break
            split, is_synthetic = _scene_split(folder.name, train_ratio, val_ratio)
            if split != "train" or is_synthetic:
                # Zo syntetickej scény sa negatívy neberú: jej „po" je ten istý čistý
                # podklad, do ktorého sme vlepili inštancie, takže by to bol duplikát.
                continue
            afters = sorted(
                (p for p in _list_images(folder) if _is_real_after_image(p)),
                key=lambda p: p.name.casefold(),
            )
            if not afters:
                continue
            image = cv2.imread(str(afters[0]), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            for y0, x0, y1, x1 in _iter_tiles(height, width, tile_size, tile_overlap):
                if written >= after_negatives:
                    break
                tile_key = folder.name + "__" + afters[0].stem + "__y%d_x%d__neg" % (y0, x0)
                image_tile = image[y0:y1, x0:x1]
                out_h, out_w = image_tile.shape[:2]
                if pad_tiles:
                    image_tile = _pad_to_square(image_tile, tile_size)
                    out_h = out_w = tile_size
                _write_tile(image_tile, [], tile_key, "train", out_w, out_h)
                written += 1
                stats["per_split"]["train"] += 1
        stats["tiles_after_neg"] = written

    kept = (stats["tiles_with_trash"] + stats["tiles_empty_kept"] + stats["tiles_after_neg"]
            + stats.get("full_frames", 0) + stats.get("full_frame_neg", 0))
    stride = tile_size - int(tile_size * tile_overlap)
    print("")
    print("=== Dlaždicové rezanie ===")
    print("  dlaždica %d, prekrytie %.2f (krok %d)" % (tile_size, tile_overlap, stride))
    print("  spracovaných scén:    %d" % stats["scenes"])
    print("  prezretých dlaždíc:   %d" % stats["tiles_total"])
    print("    z toho s odpadom:   %d" % stats["tiles_with_trash"])
    print("    prázdnych:          %d -> vzaté %d (podiel %.2f)" % (
        stats["tiles_empty_seen"], stats["tiles_empty_kept"], empty_ratio))
    print("  negatívov z 'po':     %d" % stats["tiles_after_neg"])
    if stats.get("full_frames"):
        print("  celých snímok:        %d" % stats["full_frames"])
    if stats.get("full_frame_neg"):
        print("  celých negatívov:     %d" % stats["full_frame_neg"])
    print("  SPOLU v datasete:     %d" % kept)
    print("  podľa splitov: train %d, val %d, test %d" % (
        stats["per_split"]["train"], stats["per_split"]["val"], stats["per_split"]["test"]))
    if stats["skipped_pairs"]:
        print("  preskočených párov (nečitateľných): %d" % stats["skipped_pairs"])
    if dry_run:
        print("  DRY RUN -- nič sa nezapísalo")


def build_dataset(
    src_root: Path,
    out_root: Path,
    train_ratio: float,
    val_ratio: float,
    min_area: int,
    dry_run: bool,
    limit: int | None,
    exclude_dirs: set[str] | None = None,
) -> None:
    excluded = {name.casefold() for name in (exclude_dirs or set())}
    folders = [p for p in src_root.iterdir() if p.is_dir() and not _should_exclude_folder(p, excluded)]
    if not folders:
        raise RuntimeError(f"No folders found in {src_root}")

    images_written = 0
    skipped = 0

    for folder in sorted(folders, key=lambda path: path.name.casefold()):
        images = _list_images(folder)
        if not images:
            continue

        befores: dict[str | None, Path] = {}
        masks: dict[str | None, Path] = {}

        for img in images:
            prefix, num = _parse_numbered_name(img)
            if _is_before_image(img):
                befores[num] = img
            elif _is_mask_image(img):
                masks[num] = img

        for num, before_path in befores.items():
            mask_path = masks.get(num)
            if mask_path is None:
                if num is None and len(masks) == 1:
                    mask_path = next(iter(masks.values()))
                else:
                    mask_path = _select_mask_file(images, before_path)
                if mask_path is None:
                    skipped += 1
                    continue

            split = _deterministic_split(f"{folder.name}_{before_path.name}", train_ratio, val_ratio)
            image_id = f"{folder.name}__{before_path.stem}"

            if dry_run:
                images_written += 1
                if limit and images_written >= limit:
                    return
                continue

            img_out = out_root / "images" / split / f"{image_id}{before_path.suffix.lower()}"
            label_out = out_root / "labels" / split / f"{image_id}.txt"
            img_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)

            image = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
            if image is None:
                skipped += 1
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                skipped += 1
                continue

            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            binary = (mask > 0).astype(np.uint8) * 255
            polygons = _mask_to_polygons(binary, min_area=min_area)
            if not polygons:
                skipped += 1
                continue

            cv2.imwrite(str(img_out), image)
            _write_label(label_out, polygons, image.shape[1], image.shape[0])

            images_written += 1
            if limit and images_written >= limit:
                return

    print(f"Images written: {images_written}")
    print(f"Skipped samples: {skipped}")


def write_data_yaml(out_root: Path) -> None:
    data = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "trash"},
    }
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YOLO26-seg dataset from custom masks.")
    parser.add_argument(
        "--src-root",
        type=Path,
        default=DEFAULT_SRC_ROOT,
        help="Source root with before/mask pairs in subfolders.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output root for YOLO dataset.",
    )
    parser.add_argument("--train", type=float, default=0.8, help="Train split ratio.")
    parser.add_argument("--val", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--min-area", type=int, default=50, help="Minimum mask area per instance.")
    parser.add_argument("--dry-run", action="store_true", help="Scan only, do not write files.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on samples.")
    parser.add_argument(
        "--exclude-dirs",
        nargs="*",
        default=["bonus"],
        help="Folder names to skip (case-insensitive).",
    )
    parser.add_argument(
        "--after-negatives",
        type=int,
        default=0,
        help="Also add up to N clean 'after' photos as background-only train images.",
    )

    parser.add_argument(
        "--tiles",
        action="store_true",
        help="Dlaždicový režim: rezať scény na dlaždice podľa mierky inferencie (úloha P1).",
    )
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE_DEFAULT, help="Strana dlaždice v px.")
    parser.add_argument(
        "--tile-overlap", type=float, default=TILE_OVERLAP_DEFAULT,
        help="Podiel prekrytia dlaždíc (musí zodpovedať tile_overlap_ratio v config.py).",
    )
    parser.add_argument(
        "--empty-ratio", type=float, default=0.15,
        help="Aký podiel prázdnych dlaždíc ponechať ako pozadie (0 = žiadna, 1 = všetky).",
    )
    parser.add_argument(
        "--no-pad-tiles", action="store_true",
        help="Nedopĺňať okrajové dlaždice nulami do štvorca (predvolene dopĺňame, ako inferencia).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95, help="Kvalita JPEG pre dlaždice.")
    parser.add_argument(
        "--mixed", action="store_true",
        help="Zmes: dlaždice + celé snímky (kontext) + negatívy. Vyžaduje --tiles.",
    )
    parser.add_argument(
        "--full-frame-negatives", type=int, default=0,
        help="Koľko celých snímok 'po' pridať ako pozadie (iba s --mixed).",
    )
    parser.add_argument(
        "--extra-src-root", type=Path, action="append", default=None, dest="extra_src_roots",
        help="Dodatočný koreň so scénami (dá sa opakovať). Pre syntetiku: "
             "leží osobitne, aby sa nedostala do !masks_for_training, ktorý číta eval.",
    )

    args = parser.parse_args()
    src_root = args.src_root
    out_root = args.out_root
    exclude_dirs = set(args.exclude_dirs or [])

    if args.train + args.val > 1.0 + 1e-9:
        raise ValueError("Train + val must be <= 1.0")
    if args.train + args.val >= 1.0 - 1e-9 and not args.tiles:
        raise ValueError("Train + val must be < 1.0 (test split needed in non-tile mode)")

    if args.tiles:
        if not args.dry_run:
            for split in ("train", "val", "test"):
                (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
                (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        build_tiled_dataset(
            src_root=src_root,
            out_root=out_root,
            train_ratio=args.train,
            val_ratio=args.val,
            min_area=args.min_area,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            empty_ratio=args.empty_ratio,
            after_negatives=args.after_negatives,
            pad_tiles=not args.no_pad_tiles,
            jpeg_quality=args.jpeg_quality,
            dry_run=args.dry_run,
            exclude_dirs=exclude_dirs,
            include_full_frames=args.mixed,
            full_frame_negatives=args.full_frame_negatives,
            extra_src_roots=args.extra_src_roots,
        )
        if not args.dry_run:
            write_data_yaml(out_root)
            print("Wrote data.yaml to " + str(out_root / "data.yaml"))
        return

    if not args.dry_run:
        for split in ("train", "val", "test"):
            (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    build_dataset(
        src_root=src_root,
        out_root=out_root,
        train_ratio=args.train,
        val_ratio=args.val,
        min_area=args.min_area,
        dry_run=args.dry_run,
        limit=args.limit,
        exclude_dirs=exclude_dirs,
    )

    if not args.dry_run and args.after_negatives > 0:
        add_after_negatives(
            src_root, out_root, args.after_negatives, exclude_dirs, args.train, args.val
        )

    if not args.dry_run:
        write_data_yaml(out_root)
        print(f"Wrote data.yaml to {out_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
