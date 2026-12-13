"""Uskutočniteľnosť kontroly paralaxy proti prefoteniu obrazovky — bez nového nakrúcania.

Otázka
------
Po fotke „po“ by aplikácia urobila 2–3 snímky pri plynulom posune telefónu. Obrazovka je
rovina: všetky jej snímky vysvetlí jedna homografia. Skutočná scéna je priestorová a pri
posune kamery sa bližšie predmety posunú viac než vzdialenejšie; vtedy body vysvetlí
fundamentálna matica (epipolárna geometria), homografia nie.

Miera paralaxy p = 1 − (inliery homografie / inliery fundamentálnej matice) na tých istých
zhodách SIFT. Pri rovine p ≈ 0, pri priestorovej scéne s posunom kamery p > 0.

Čo sa dá zmerať bez nakrúcania
------------------------------
1. Poctivé scény: 55 dvojíc „pred/po“ s ručnými maskami. Medzi fotkou pred a po sa telefón
   v ruke posunul. Oblasť odpadu (maska, rozšírená) sa vylúči, aby sa merala len scéna.
   Ukáže, koľko poctivých scén vyzerá ploché (riziko nesprávneho odmietnutia).
2. Obrazovka: fotka „po“ ako rovinná textúra a dva pohľady kamery na ňu (rotácia, posun,
   perspektíva) s moaré, odleskom, šumom snímača, rozmazaním a kompresiou JPEG. Fyzika je
   jasná (rovina = homografia); simulácia meria, ako veľmi rušenia zhoršia rozlíšenie.

Obmedzenie: dvojice „pred/po“ nie sú snímky jedného plynulého pohybu. Posun medzi nimi je
náhodný a niekedy takmer nulový (otočenie na mieste dá homografiu aj pri priestorovej scéne),
takže výsledok na poctivých scénach je skôr horný odhad podielu „plochých“ scén pri
kontrole, ktorá by posun vyžadovala.

    python tools/exp_parallax_feasibility.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "metrics"))
from extract_method_metrics import discover_pairs  # noqa: E402

SRC = _PROJEKT.parent / "Dataset" / "!masks_for_training"
OUT = _PROJEKT / "results" / "parallax" / "parallax_feasibility.json"
MAX_SIDE = 1280
H_THRESH = 2.0   # px pri 1280, reprojekčná chyba homografie
F_THRESH = 1.0   # px pri 1280, Sampsonova vzdialenosť fundamentálnej matice
MIN_MATCHES = 40


def _load(path: str, max_side: int = MAX_SIDE) -> np.ndarray | None:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    scale = max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return image


def parallax(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray | None = None) -> dict | None:
    """Miera paralaxy medzi dvoma snímkami; `mask_a` (255 = vylúčiť) platí pre snímku a."""
    sift = cv2.SIFT_create(nfeatures=4000)
    allow = None if mask_a is None else (mask_a == 0).astype(np.uint8) * 255
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), allow)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(ka) < MIN_MATCHES or len(kb) < MIN_MATCHES:
        return None
    matches = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_MATCHES:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, h_in = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, H_THRESH, maxIters=5000, confidence=0.999)
    F, f_in = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, F_THRESH, 0.999, 5000)
    if H is None or F is None or h_in is None or f_in is None:
        return None
    nh, nf = int(h_in.sum()), int(f_in.sum())
    if nf < MIN_MATCHES // 2:
        return None
    # Medián reprojekčnej chyby homografie na inlieroch F: pri rovine ~1 px, pri paralaxe viac.
    inl = f_in.ravel().astype(bool)
    proj = cv2.perspectiveTransform(pa[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    resid = float(np.median(np.linalg.norm(proj - pb[inl], axis=1)))
    # Veľkosť posunu obrazu (medián dĺžky zhody) — či sa kamera vôbec pohla.
    shift = float(np.median(np.linalg.norm(pa[inl] - pb[inl], axis=1)))
    return {"matches": len(good), "h_inliers": nh, "f_inliers": nf,
            "parallax": max(0.0, 1.0 - nh / nf), "h_residual_px": resid, "median_shift_px": shift}


# --- simulácia obrazovky ----------------------------------------------------------------

def _camera_homography(w: int, h: int, rng: random.Random, strength: float) -> np.ndarray:
    """Pohľad na rovinu: malá rotácia, posun a perspektíva (rovina = vždy homografia)."""
    f = 1.1 * max(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    ax, ay, az = (math.radians(rng.uniform(-strength, strength)) for _ in range(3))
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    # Rovina z = d, kamera posunutá o t (rovnaké jednotky ako d); H = K (R − t nᵀ / d) K⁻¹.
    d = 1.0
    t = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1)])
    n = np.array([0, 0, 1.0])
    H = K @ (R - np.outer(t, n) / d) @ np.linalg.inv(K)
    return H / H[2, 2]


def _moire(h: int, w: int, rng: random.Random) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, math.pi)
    period = rng.uniform(3.0, 9.0)
    wave = np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * 2 * math.pi / period)
    return (wave * rng.uniform(4, 12)).astype(np.float32)


def _glare(h: int, w: int, rng: random.Random) -> np.ndarray:
    cy, cx = rng.uniform(0.1, 0.9) * h, rng.uniform(0.1, 0.9) * w
    sigma = rng.uniform(0.08, 0.2) * max(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)) * rng.uniform(40, 110)).astype(np.float32)


def screen_view(texture: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    h, w = texture.shape[:2]
    H = _camera_homography(w, h, rng, strength)
    view = cv2.warpPerspective(texture, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 20))
    view = view.astype(np.float32)
    # Odlesk a moaré sa s obrazom na obrazovke nehýbu (závisia od polohy kamery a svetla).
    view += _moire(h, w, rng)[..., None]
    view += _glare(h, w, rng)[..., None]
    view += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 6), view.shape)
    view = cv2.GaussianBlur(np.clip(view, 0, 255).astype(np.uint8), (0, 0), rng.uniform(0.4, 1.2))
    ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]  # noqa: E731
    return {"n": len(v), "min": v[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": v[-1]}


def main() -> None:
    rng = random.Random(0)
    pairs, _ = discover_pairs(SRC)
    honest = []
    for entry in pairs:
        a, b = _load(entry["before_path"]), _load(entry["after_path"])
        mask = cv2.imread(entry["ground_truth_mask_path"], cv2.IMREAD_GRAYSCALE)
        if a is None or b is None or mask is None:
            continue
        mask = cv2.resize(mask, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.dilate((mask > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        res = parallax(a, b, mask)
        if res:
            honest.append({"pair": entry["pair_id"], **res})
        print(f"poctivá {entry['pair_id']}: {res and round(res['parallax'], 3)}", flush=True)

    screens = []
    for k, entry in enumerate(pairs):
        texture = _load(entry["after_path"])
        if texture is None:
            continue
        for strength in (3.0, 8.0):
            v1, v2 = screen_view(texture, rng, strength), screen_view(texture, rng, strength)
            res = parallax(v1, v2)
            if res:
                screens.append({"pair": entry["pair_id"], "strength_deg": strength, **res})
        print(f"obrazovka {k + 1}/{len(pairs)}", flush=True)

    hp = [r["parallax"] for r in honest]
    sp = [r["parallax"] for r in screens]
    report = {"honest": _quantiles(hp), "screen": _quantiles(sp)}
    # Prah: najvyššia paralaxa simulovanej obrazovky (so 100 % zachytením na simulácii)
    # a podiel poctivých scén pod ním (tie by kontrola nesprávne odmietla).
    for name, thr in (("max_screen", max(sp) if sp else float("nan")),
                      ("p95_screen", sorted(sp)[int(0.95 * (len(sp) - 1))] if sp else float("nan"))):
        flagged = [r["pair"] for r in honest if r["parallax"] <= thr]
        caught = sum(1 for v in sp if v <= thr)
        report[name] = {"threshold": thr, "screens_caught": [caught, len(sp)],
                        "honest_flagged": [len(flagged), len(honest)], "honest_flagged_pairs": flagged}
    report["honest_lowest"] = sorted(honest, key=lambda r: r["parallax"])[:8]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"report": report, "honest": honest, "screens": screens}, ensure_ascii=False, indent=1),
                   encoding="utf-8")

    print()
    print("poctivé scény:", report["honest"])
    print("simulovaná obrazovka:", report["screen"])
    for name in ("max_screen", "p95_screen"):
        r = report[name]
        print(f"prah {name} = {r['threshold']:.3f}: obrazovka zachytená {r['screens_caught'][0]}/{r['screens_caught'][1]}, "
              f"poctivé nesprávne odmietnuté {r['honest_flagged'][0]}/{r['honest_flagged'][1]}")
    print("najplochšie poctivé:", [(r["pair"], round(r["parallax"], 3), round(r["median_shift_px"], 1))
                                   for r in report["honest_lowest"]])
    print(f"zapísané: {OUT.relative_to(_PROJEKT)}")


if __name__ == "__main__":
    main()
