"""Recall detektora podľa veľkosti objektov — a koľko to stojí verdikt.

Prečo
-----
Na scéne «25 easy» detektor nenašiel ohorky na štrku pri IoU 0.885 pre scénu ako celok.
Otázku «je to kritické» sa nedá rozhodnúť od oka, lebo má dve rôzne strany:

    * **podľa počtu** môže byť malých objektov veľa — ohorkov na scéne býva desiatka;
    * **podľa plochy** takmer nič nevážia, a verdikt sa počíta z úbytku PLOCHY.

Teda malý objekt, ktorý sa nenašiel, verdikt takmer neposúva — AK je na scéne
niečo veľké. Nebezpečné sú scény, kde malé tvorí hlavný podiel plochy odpadu:
tam je detektor slepý na «pred», úbytok plochy je blízko nule a skutočné upratovanie dostane
«neupratané». Skript nachádza také scény menovite.

Čo sa počíta
-------------
Každá súvislá komponenta ručnej masky je samostatný objekt. Objekt sa pokladá za nájdený,
ak predikovaná maska pokrýva aspoň `--cover` jeho pixelov. Plocha — v podieloch
snímky, aby boli scény rôzneho rozlíšenia porovnateľné.

    python tools/recall_by_size.py --pairs-root <Dataset/!masks_for_training> --pred-root <results/yolo26_seg>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "metrics"))

# Hranice košov podľa plochy objektu, v podieloch snímky 12 Mpx. 0.0001 snímky je ~1200 px,
# teda ohorok z vzdialenosti pár metrov; 0.001 — balík alebo pohár.
BINS = [
    ("drobné     < 0.01 %", 0.0, 0.0001),
    ("malé    0.01–0.1 %", 0.0001, 0.001),
    ("stredné  0.1–1 %",   0.001, 0.01),
    ("veľké      > 1 %",   0.01, 1.0),
]


def _artifact_tag(pair: dict) -> str:
    """Názov adresára artefaktov — presne tým istým pravidlom ako pri runneri.

    Názov sa nedá odvodiť z pair_id: pre druhý pár priečinka 43 je pair_id "43#2",
    a runner stavia názov z cesty k snímke a volá ho "43_pair2". Prvá verzia
    tohto skriptu skladala názov z pair_id a ticho čítala masky CUDZIEHO páru.
    """
    sys.path.insert(0, str(_PROJEKT / "launcher"))
    from method_scripts.yolo26_seg.runner import Yolo26SegRunner
    runner = Yolo26SegRunner.__new__(Yolo26SegRunner)
    return runner._pair_folder_name(Path(pair["before_path"]), Path(pair["after_path"]))


def latest_artifact(pred_root: Path, pair: dict) -> Path | None:
    """Posledný adresár artefaktov pre pár."""
    tag = _artifact_tag(pair)
    cands = sorted(p for p in pred_root.glob("*__" + tag) if (p / "before_masks.png").exists())
    return cands[-1] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-root", type=Path, required=True)
    ap.add_argument("--pred-root", type=Path, required=True,
                    help="adresár s artefaktmi pipeline (results/yolo26_seg)")
    ap.add_argument("--cover", type=float, default=0.3,
                    help="podiel pixelov objektu pokrytý predikciou, aby sa pokladal za nájdený")
    ap.add_argument("--small-share", type=float, default=0.5,
                    help="scéna je «nebezpečná», ak malé+drobné dávajú viac než tento podiel plochy odpadu")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs

    pairs, _ = discover_pairs(args.pairs_root)
    per_bin = {name: {"n": 0, "found": 0, "area": 0.0} for name, _, _ in BINS}
    risky: list[tuple[str, float, float, int]] = []
    missing = 0

    for pair in pairs:
        art = latest_artifact(args.pred_root, pair)
        if art is None:
            missing += 1
            continue
        gt = cv2.imread(str(pair["ground_truth_mask_path"]), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(art / "before_masks.png"), cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            missing += 1
            continue
        # Masky sa upravujú na 2D: cv2.resize vracia (h, w, 1), keď jedna zo strán
        # zdroja je rovná 1, a vtedy po prvkoch & s 2D maskou objektu padá.
        if gt.ndim == 3:
            gt = gt[..., 0]
        if pred.ndim == 3:
            pred = pred[..., 0]
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            if pred.ndim == 3:
                pred = pred[..., 0]
        gt_b, pred_b = gt > 0, pred > 0
        frame = float(gt.size)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(gt_b.astype(np.uint8), connectivity=8)
        scene_area = {name: 0.0 for name, _, _ in BINS}
        scene_found_small, scene_small = 0, 0
        for i in range(1, n):
            area_px = stats[i, cv2.CC_STAT_AREA]
            frac = area_px / frame
            obj = labels == i
            found = (pred_b & obj).sum() / max(area_px, 1) >= args.cover
            for name, lo, hi in BINS:
                if lo <= frac < hi:
                    per_bin[name]["n"] += 1
                    per_bin[name]["found"] += int(found)
                    per_bin[name]["area"] += frac
                    scene_area[name] += frac
                    if hi <= 0.001:
                        scene_small += 1
                        scene_found_small += int(found)
                    break

        total = sum(scene_area.values())
        if total > 0:
            small_share = (scene_area[BINS[0][0]] + scene_area[BINS[1][0]]) / total
            if small_share > args.small_share:
                found_share = scene_found_small / scene_small if scene_small else 1.0
                risky.append((str(pair["pair_id"]), small_share, found_share, scene_small))

    total_area = sum(v["area"] for v in per_bin.values()) or 1.0
    total_n = sum(v["n"] for v in per_bin.values()) or 1

    print("spracovaných scén: %d (bez artefaktov: %d)" % (len(pairs) - missing, missing))
    print("objekt sa pokladá za nájdený pri pokrytí >= %.0f %% jeho pixelov" % (args.cover * 100))
    print()
    print("%-22s %9s %9s %11s %14s" % ("veľkosť objektu", "objektov", "nájdené", "podiel počtu", "podiel plochy"))
    print("-" * 70)
    for name, _, _ in BINS:
        v = per_bin[name]
        rate = "%.0f %%" % (100 * v["found"] / v["n"]) if v["n"] else "—"
        print("%-22s %9d %9s %10.0f %% %13.1f %%" % (
            name, v["n"], rate, 100 * v["n"] / total_n, 100 * v["area"] / total_area))

    print()
    print("Scény, kde malé a drobné dávajú viac než %.0f %% plochy odpadu (%d z %d):"
          % (args.small_share * 100, len(risky), len(pairs) - missing))
    if risky:
        print("%-14s %18s %20s %10s" % ("scéna", "podiel malého", "z toho nájdené", "objektov"))
        for pid, share, found, cnt in sorted(risky, key=lambda r: r[2]):
            print("%-14s %17.0f %% %19.0f %% %10d" % (pid[:13], 100 * share, 100 * found, cnt))
    else:
        print("  žiadne — všade plochu odpadu držia stredné a veľké objekty")


if __name__ == "__main__":
    main()
