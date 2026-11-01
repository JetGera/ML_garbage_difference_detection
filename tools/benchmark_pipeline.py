"""Замер ПОЛНОГО пайплайна на пару: относимость -> совпадение сцен -> детектор -> вердикт.

Повторяет порядок и состав `api/server.py::analyze_pair`, но без HTTP и без загрузки файлов,
чтобы измерить именно вычисления. Печатает разбивку по этапам — это и есть бюджет времени
для цели «≤ 3 с на пару».

    python tools/benchmark_pipeline.py --pairs-root <Dataset/!masks_for_training> --limit 8
    python tools/benchmark_pipeline.py --pairs-root ... --no-artifacts   # без записи картинок
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))


class Stage:
    """Замеряет один этап; хранит все прогоны для медианы."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.samples: list[float] = []

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.samples.append((time.perf_counter() - self._t) * 1000.0)
        return False

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1, help="прогонов на прогрев (не считаются)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-artifacts", action="store_true",
                    help="не писать картинки на диск (замер чистых вычислений)")
    ap.add_argument("--method", default=None,
                    help="метод пайплайна: yolo26_seg (детектор) или hybrid (YOLO+dirty+CLIP+анти-тампер). "
                         "По умолчанию берётся METHOD_ID из api/.env")
    ap.add_argument("--min-side", type=int, default=1600,
                    help="брать только сцены с этой стороной и больше (1600 = порог тайлинга); 0 = все")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs
    from runners import create_runner
    from api.config import load_config
    from api.verdict import build_pair_verdict

    pairs, _ = discover_pairs(args.pairs_root)
    # Порядок пар лексикографический, и первые из них — мелкие сцены (521-1440 px),
    # где тайлинг вообще не включается. Замер на них показал бы 226 мс и ввёл в заблуждение:
    # тяжёлый случай — это 12-Мп кадр с 15 тайлами. Из 52 сцен крупных 35.
    if args.min_side > 0:
        import cv2 as _cv
        keep = []
        for p in pairs:
            im = _cv.imread(p["before_path"])
            if im is not None and max(im.shape[:2]) >= args.min_side:
                keep.append(p)
        print("сцен с длинной стороной >= %d: %d из %d" % (args.min_side, len(keep), len(pairs)))
        pairs = keep
    pairs = pairs[: args.limit + args.warmup]
    if not pairs:
        raise SystemExit("пары не найдены")

    cfg = load_config()
    print("=== ПОЛНЫЙ ПАЙПЛАЙН, %d пар (+%d на прогрев) ===" % (args.limit, args.warmup))
    print("устройство: %s | запись артефактов: %s" % (
        args.device, "нет" if args.no_artifacts else "да"))

    # Компоненты те же и в том же порядке, что в api/server.py::analyze_pair.
    t_load = Stage("загрузка моделей")
    with t_load:
        # Те же фабрики, что в api/server.py — иначе замер не отражает прод.
        try:
            from api.server import get_relevance_gate, get_scene_matcher  # type: ignore
            gate, matcher = get_relevance_gate(), get_scene_matcher()
        except Exception as exc:
            print("ВНИМАНИЕ: гейты не загрузились (%s: %s) — замер будет неполным"
                  % (type(exc).__name__, str(exc)[:80]))
            gate = matcher = None
        print("  относимость: %s | совпадение сцен: %s" % (
            "есть" if gate is not None else "НЕТ", "есть" if matcher is not None else "НЕТ"))
        method = args.method or cfg.method_id
        runner = create_runner(method, device=args.device)
        print("  метод пайплайна: %s" % method)

    if args.no_artifacts:
        # Запись пяти PNG (две из них 4032x3024) стоит ~1.3 с на пару и нужна только eval_cv.
        import utils.io_utils as io_utils  # type: ignore
        io_utils.write_image = lambda path, image: None
        try:
            import method_scripts.yolo26_seg.runner as yr  # type: ignore
            yr.write_image = lambda path, image: None
        except Exception:
            pass

    st = {n: Stage(n) for n in ("относимость", "совпадение сцен", "детектор", "вердикт")}
    totals: list[float] = []

    # Пиковая VRAM — связывающее ограничение целевой машины (8 ГБ), а не время.
    # Без этой цифры нельзя сказать, поедет ли конфигурация на ноутбуке вообще.
    try:
        import torch as _torch
        _cuda = _torch.cuda.is_available() and str(args.device).startswith("cuda")
    except Exception:
        _torch, _cuda = None, False
    if _cuda:
        _torch.cuda.reset_peak_memory_stats()

    for i, p in enumerate(pairs):
        before, after = Path(p["before_path"]), Path(p["after_path"])
        warm = i < args.warmup
        t0 = time.perf_counter()

        if gate is not None:
            with st["относимость"] if not warm else Stage("_"):
                try:
                    gate.check_pair(before, after)
                except Exception:
                    pass
        if matcher is not None:
            with st["совпадение сцен"] if not warm else Stage("_"):
                try:
                    matcher.match(before, after)
                except Exception:
                    pass
        with st["детектор"] if not warm else Stage("_"):
            result = runner.analyze(before, after)
        with st["вердикт"] if not warm else Stage("_"):
            build_pair_verdict(result, cfg, pair_index=0)

        total = (time.perf_counter() - t0) * 1000.0
        if not warm:
            totals.append(total)
        print("  [%2d/%d] %-10s %s%.0f мс" % (
            i + 1, len(pairs), p["pair_id"], "(прогрев) " if warm else "", total))

    print()
    print("загрузка моделей (разово): %.0f мс" % t_load.median)
    print()
    print("%-20s %10s %10s" % ("этап", "медиана", "доля"))
    print("-" * 42)
    med_total = statistics.median(totals) if totals else 1.0
    for name in ("относимость", "совпадение сцен", "детектор", "вердикт"):
        m = st[name].median
        if m:
            print("%-20s %8.0f мс %8.0f %%" % (name, m, 100 * m / med_total))
    print("-" * 42)
    print("%-20s %8.0f мс" % ("ИТОГО медиана", med_total))
    if totals:
        print("%-20s %8.0f мс" % ("минимум", min(totals)))
        print("%-20s %8.0f мс" % ("максимум", max(totals)))
    print()
    print("ЦЕЛЬ: <= 3000 мс -> %s" % ("ДОСТИГНУТА" if med_total <= 3000 else
                                      "НЕ достигнута, нужно снять %.0f мс" % (med_total - 3000)))
    if _cuda:
        peak_alloc = _torch.cuda.max_memory_allocated() / 2**30
        peak_res = _torch.cuda.max_memory_reserved() / 2**30
        total = _torch.cuda.get_device_properties(0).total_memory / 2**30
        print()
        print("VRAM пик: занято %.2f ГБ, зарезервировано %.2f ГБ из %.1f ГБ (%s)"
              % (peak_alloc, peak_res, total, _torch.cuda.get_device_name(0)))
        # Запас считаем по зарезервированной памяти: именно её аллокатор держит
        # за собой, и именно она упирается в предел при следующем большом кадре.
        print("ПАМЯТЬ 8 ГБ: %s (зарезервировано %.2f ГБ)"
              % ("влезает" if peak_res < 7.0 else "НА ГРАНИ или не влезает", peak_res))


if __name__ == "__main__":
    main()
