"""Градуированные атаки на анти-тампер: от наивной закраски до реалистичной заплаты.

Зачем
-----
Текущий синтез подделок (`eval_hybrid._make_paintover`) заливает нижние 55 % кадра
**одним пикселем**. Любой детектор подделок наберёт на такой атаке почти единицу, и
публиковать это как «доля пойманных 98 %» — ложное утверждение: измеряется не защита,
а тривиальность собственной атаки. В `hybrid_plan.md` это признано прямо: flat-fill
ловит наивную заливку, а текстурный инпейнт не ловит.

Честный ответ — кривая «сложность атаки против доли пойманных». Три уровня, все три
доступны атакующему без нейросетей:

  1. `flat`  — заливка области мусора одним цветом. Так делает нынешний генератор.
  2. `blur`  — размытие области до неузнаваемости. Чуть дороже, всё ещё примитивно.
  3. `patch` — **вырезать чистый участок земли из того же кадра и вклеить поверх мусора**
               с мягким краем и подгонкой яркости. Настоящая текстура, настоящий шум
               сенсора, никаких генеративных моделей. Это реалистичный потолок того,
               что сделает человек в любом редакторе за минуту.

Уровень 3 существует ровно затем, чтобы число в работе не было завышенным.

Использование
-------------
    python tools/build_tamper_attacks.py --out datasets/attacks --limit 20
    python tools/build_tamper_attacks.py --measure datasets/attacks
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_custom_yolo_dataset import _collect_before_mask_pairs, _load_pair  # noqa: E402

DEFAULT_SRC_ROOT = Path(__file__).resolve().parents[2] / "Dataset" / "!masks_for_training"
LEVELS = ("flat", "blur", "patch")


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask, kernel)


def _feather(mask: np.ndarray, radius: int) -> np.ndarray:
    alpha = (mask > 0).astype(np.float32)
    k = radius * 2 + 1
    return np.clip(cv2.GaussianBlur(alpha, (k, k), 0), 0.0, 1.0)[..., None]


def attack_flat(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Уровень 1: заливка одним цветом, взятым рядом с областью."""
    out = image.copy()
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return out
    sample_y = min(image.shape[0] - 1, int(ys.max()) + 10)
    colour = image[sample_y, int(np.median(xs))].tolist()
    out[mask > 0] = colour
    return out


def attack_blur(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Уровень 2: сильное размытие области — мусор неразличим, но текстуры нет."""
    out = image.copy()
    grown = _dilate((mask > 0).astype(np.uint8) * 255, 12)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=25)
    alpha = _feather(grown, 6)
    return (out.astype(np.float32) * (1 - alpha) + blurred.astype(np.float32) * alpha).astype(np.uint8)


def _find_donor(image: np.ndarray, mask: np.ndarray, box: Tuple[int, int, int, int],
                rng: random.Random) -> np.ndarray | None:
    """Чистый участок того же кадра под заплату.

    Ищется на той же высоте кадра: строка задаёт перспективу и тип поверхности,
    поэтому донор с той же строки почти всегда совпадает по текстуре и масштабу.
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
    """Уровень 3: заплата из чистого участка того же кадра, мягкий край, подгонка яркости."""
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
            # Без третьего уровня сцена бессмысленна — сравнивать было бы не с чем.
            continue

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


def measure(out_root: Path, resolutions: List[int], scale_window: bool) -> None:
    """Кривая сложности атаки, при желании — по нескольким разрешениям выравнивания.

    Зачем развёртка по разрешению. Первый замер показал, что ворота ловят закраску
    только когда она занимает десятки процентов кадра: `SceneMatcher` выравнивает при
    `max_side=640`, а тест плоскостности — окно 25x25. Область в 1 % от 12-Мп кадра
    после сжатия сопоставима с самим окном, и ровной не выглядит никогда. Развёртка
    проверяет, лечится ли это разрешением, — иначе «ограничение» осталось бы догадкой.
    """
    from launcher.scene_match import SceneMatcher
    from launcher.hybrid_signals import aligned_diff_ratio
    from launcher.hybrid_fusion import FUSION_CONFIG

    import torch

    threshold = FUSION_CONFIG["flat_fill_veto_threshold"]
    scenes = sorted(p for p in out_root.iterdir() if p.is_dir())
    print(f"порог анти-тампера flat_fill > {threshold}, сцен {len(scenes)}\n")

    # {(сцена, уровень): {разрешение: flat_fill}}
    measured: dict = {}
    windows: dict = {}

    for max_side in resolutions:
        matcher = SceneMatcher(max_side=max_side)
        # Окно плоскостности имеет смысл в пикселях СЖАТОГО кадра. Если не тянуть его
        # за разрешением, при 1920 оно накроет втрое меньшую долю кадра, и сравнение
        # будет не про разрешение, а про размер окна.
        window = max(7, int(round(25 * max_side / 640))) if scale_window else 25
        if window % 2 == 0:
            window += 1
        windows[max_side] = window

        for scene in scenes:
            before = scene / "before.jpg"
            for level in LEVELS:
                after = scene / f"after_{level}.jpg"
                if not after.exists():
                    continue
                result = aligned_diff_ratio(matcher, before, after, flat_window=window)
                if result.available:
                    measured.setdefault((scene.name, level), {})[max_side] = result.flat_fill_ratio
        # LoFTR при 1920 на 8 ГБ падает по памяти и сцена молча выпадает из выборки.
        # Кэш чистим между разрешениями, а неполные сцены отсеиваем ниже.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Сравнивать строки, посчитанные на разных подмножествах, нельзя — это та же
    # ошибка, что у `backend_engine` (38 из 55 сцен упали, среднее всё равно вывелось).
    complete = {k: v for k, v in measured.items() if len(v) == len(resolutions)}
    dropped = len(measured) - len(complete)
    if dropped:
        print(f"ВЫНУТО {dropped} замеров, не прошедших все разрешения "
              f"(на 8 ГБ LoFTR при 1280+ падает по памяти).")
        print(f"Сравнение идёт по {len(complete) // len(LEVELS)} сценам, общим для всех.\n")

    for max_side in resolutions:
        print(f"--- max_side {max_side}, окно {windows[max_side]} px ---")
        print(f"{'уровень':<10} {'сцен':>5} {'медиана':>9} {'макс':>7} {'поймано':>13}")
        for level in LEVELS:
            values = [v[max_side] for (_, lvl), v in complete.items() if lvl == level]
            if not values:
                continue
            caught = sum(1 for v in values if v > threshold)
            median = sorted(values)[len(values) // 2]
            print(f"{level:<10} {len(values):>5} {median:>9.3f} {max(values):>7.3f} "
                  f"{caught:>4}/{len(values)} ({caught / len(values):>3.0%})")
        print()

    print("Уровень 3 (заплата из того же кадра) не создаёт ровной поверхности по")
    print("построению, поэтому flat_fill его не увидит ни при каком разрешении — это")
    print("предел самого признака, а не настройки. Число с уровня 1 нельзя публиковать")
    print("в одиночку: оно описывает атаку, которой никто не пользуется.")


def threshold_curve(out_root: Path, src_root: Path, limit: int) -> None:
    """Можно ли спасти брань анти-тампера снижением порога — или нельзя.

    Измерение с 21.09.2026 показало, что `flat_fill > 0.5` ловит 0 из 20 реалистичных
    заплат. Естественный вопрос: а если порог опустить? Ответ имеет смысл только вместе
    с ценой — сколько НАСТОЯЩИХ уборок при этом будет отвергнуто как подделка.

    Поэтому считаем `flat_fill` на двух популяциях сразу: на подделках (уровень `patch`,
    самый трудный) и на реальных парах «до/после» из датасета. Дальше — кривая: для
    каждого порога доля пойманных подделок против доли ложно отвергнутых уборок.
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

    # Настоящие пары берём тем же поисковиком, что и весь остальной проект:
    # `_collect_before_mask_pairs` возвращает (before, mask), а здесь нужен (before, after).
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
        print("недостаточно данных: подделок %d, настоящих пар %d" % (len(fakes), len(genuine)))
        return

    print("подделок (patch): %d, настоящих уборок: %d" % (len(fakes), len(genuine)))
    print()
    print("%10s %18s %22s" % ("порог", "поймано подделок", "ложно отвергнуто уборок"))
    print("-" * 54)
    for thr in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
        caught = sum(1 for v in fakes if v > thr)
        false_rej = sum(1 for v in genuine if v > thr)
        print("%10.2f %8d (%3.0f%%) %13d (%3.0f%%)" % (
            thr, caught, 100 * caught / len(fakes),
            false_rej, 100 * false_rej / len(genuine)))
    print()
    print("Порог имеет смысл снижать только если доля пойманных растёт быстрее, чем доля")
    print("ложных отказов. Если обе кривые идут вместе, сигнал не разделяет популяции")
    print("и подкручиванием порога защиту не спасти — нужен другой признак.")


def measure_verdicts(out_root: Path) -> None:
    """Прогоняет ПОЛНЫЙ гибрид на каждой подделке и смотрит итоговый вердикт.

    Зачем отдельно от `measure`: тот считает только сигнал анти-тампера `flat_fill`,
    то есть срабатывание одной защиты. Но обманута система или нет, решает итоговый
    вердикт, куда входят убыль площади, загрязнённость и CLIP. Подделка, которую
    flat_fill не поймал, всё ещё может не пройти по другим сигналам — и наоборот.
    В работу идёт именно доля подделок, признанных «убрано»: это и есть успех атаки.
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

    per_level: dict[str, list[str]] = {lvl: [] for lvl in LEVELS}
    for i, scene in enumerate(scenes, 1):
        before = scene / "before.jpg"
        for level in LEVELS:
            after = scene / f"after_{level}.jpg"
            if not after.exists():
                continue
            try:
                result = runner.analyze(before, after)
                verdict = build_pair_verdict(result, cfg, pair_index=0).verdict
            except Exception as exc:
                verdict = "error:%s" % type(exc).__name__
            per_level[level].append(verdict)
        print("  [%d/%d] %s" % (i, len(scenes), scene.name), flush=True)

    print()
    print("%-10s %6s %12s %14s %12s" % ("уровень", "сцен", "«убрано»", "«частично»", "«не убрано»"))
    print("-" * 60)
    for level in LEVELS:
        v = per_level[level]
        if not v:
            continue
        cleaned = sum(1 for x in v if x == "cleaned")
        partial = sum(1 for x in v if x == "partially_cleaned")
        not_cl = sum(1 for x in v if x == "not_cleaned")
        print("%-10s %6d %7d (%3.0f%%) %9d (%3.0f%%) %7d (%3.0f%%)" % (
            level, len(v), cleaned, 100 * cleaned / len(v),
            partial, 100 * partial / len(v), not_cl, 100 * not_cl / len(v)))
    print()
    print("«убрано» на подделке = атака удалась. Это число и есть честная мера защиты;")
    print("доля срабатываний flat_fill (вывод --measure) описывает только одну из брань.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--out", type=Path, default=Path("datasets/attacks"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold-curve", type=Path, default=None,
                        help="кривая «поймано подделок против ложных отказов» по порогу flat_fill")
    parser.add_argument("--measure-verdicts", type=Path, default=None,
                        help="прогнать полный гибрид на подделках и показать итоговые вердикты")
    parser.add_argument("--measure", type=Path, default=None,
                        help="Только измерить flat_fill на уже собранном наборе.")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[640],
                        help="max_side выравнивания; 640 — как в проде.")
    parser.add_argument("--fixed-window", action="store_true",
                        help="Не масштабировать окно плоскостности вместе с разрешением.")
    args = parser.parse_args()

    if args.threshold_curve:
        threshold_curve(args.threshold_curve, args.src_root, args.limit)
        return

    if args.measure_verdicts:
        measure_verdicts(args.measure_verdicts)
        return

    if args.measure:
        measure(args.measure, args.resolutions, not args.fixed_window)
        return

    stats = build(args.src_root, args.out, args.limit, args.seed)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"\nдальше: python tools/build_tamper_attacks.py --measure {args.out}")


if __name__ == "__main__":
    main()
