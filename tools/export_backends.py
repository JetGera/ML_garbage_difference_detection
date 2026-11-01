"""Экспорт весов детектора в переносимый ONNX и в TensorRT-движок под конкретную карту.

Зачем два формата, а не один:
  ONNX   — переносим между машинами и версиями драйвера. Это то, что можно увезти
           с кластера на ноутбук с 8 ГБ VRAM.
  engine — TensorRT, собирается ПОД КОНКРЕТНУЮ карту и версию TensorRT. Движок,
           собранный на H200, на RTX 4060 не запустится: его надо пересобрать
           локально из того же ONNX. Поэтому на кластере он нужен только для
           таблицы «модель x бэкенд x время x IoU» в главе об оптимизации.

Два параметра, без которых движок молча не работает на наших данных:
  dynamic=True — пайплайн шлёт тайлы пачками по `tile_batch_size`, и последняя
                 пачка почти всегда неполная;
  batch=N      — верхний предел пачки в профиле движка. Без него профиль строится
                 под одну картинку, и ВСЕ сцены с тайлингом падают с IndexError,
                 а мелкие проходят — ошибка выглядит как «работает через раз».

    python tools/export_backends.py --weights weights/p2_c6_s1_best.pt --formats onnx engine
    python tools/export_backends.py --weights ... --formats onnx --no-half   # для CPU
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def human_size(path: Path) -> str:
    if not path.exists():
        return "—"
    mb = path.stat().st_size / 1_000_000
    return "%.1f МБ" % mb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--formats", nargs="+", default=["onnx"],
                    choices=["onnx", "engine", "torchscript"])
    ap.add_argument("--imgsz", type=int, default=1280, help="равен tile_size пайплайна")
    ap.add_argument("--no-half", action="store_true", help="fp32 вместо fp16")
    ap.add_argument("--no-dynamic", action="store_true",
                    help="фиксированный батч (неполная пачка тайлов тогда упадёт)")
    ap.add_argument("--workspace", type=int, default=8, help="ГБ под сборку TensorRT")
    ap.add_argument("--batch", type=int, default=4,
                    help="максимальный батч в профиле движка; должен быть НЕ МЕНЬШЕ "
                         "tile_batch_size пайплайна, иначе тайлы падают пачкой")
    args = ap.parse_args()

    if not args.weights.exists():
        raise SystemExit("нет файла весов: %s" % args.weights)

    from ultralytics import YOLO

    half = not args.no_half
    dynamic = not args.no_dynamic

    print("=" * 70)
    print("ЭКСПОРТ %s" % args.weights.name)
    print("  imgsz=%d  half=%s  dynamic=%s  batch=%d" % (args.imgsz, half, dynamic, args.batch))
    print("=" * 70)

    results: list[tuple[str, str, str, str]] = []
    for fmt in args.formats:
        print()
        print("--- %s ---" % fmt)
        # Модель перезагружается на каждый формат: экспорт мутирует состояние
        # (Ultralytics подменяет модуль на экспортированный), и второй экспорт
        # из того же объекта отдаёт уже сконвертированную сеть.
        model = YOLO(str(args.weights))
        t0 = time.perf_counter()
        try:
            kwargs: dict = {
                "format": fmt,
                "imgsz": args.imgsz,
                "half": half,
                "dynamic": dynamic,
                "simplify": True,
                # Профиль движка задаётся при сборке. Замер 17.09.2026: движок,
                # собранный без batch, принимал только одну картинку за раз, и
                # ВСЕ 38 сцен с тайлингом падали с IndexError, а 17 мелких (без
                # тайлинга) проходили. dynamic=True этого не покрывает — нужен
                # явный верхний предел батча.
                "batch": args.batch,
            }
            if fmt == "engine":
                kwargs["workspace"] = args.workspace
            out = model.export(**kwargs)
            elapsed = time.perf_counter() - t0
            out_path = Path(str(out))
            print("готово за %.0f с -> %s (%s)" % (elapsed, out_path, human_size(out_path)))
            results.append((fmt, str(out_path), human_size(out_path), "%.0f с" % elapsed))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print("ОШИБКА через %.0f с: %s: %s" % (elapsed, type(exc).__name__, exc))
            results.append((fmt, "—", "—", "ошибка: %s" % type(exc).__name__))

    print()
    print("%-12s %-46s %10s %10s" % ("формат", "файл", "размер", "сборка"))
    print("-" * 82)
    for fmt, path, size, took in results:
        print("%-12s %-46s %10s %10s" % (fmt, Path(path).name if path != "—" else "—", size, took))
    print()
    print("Движок .engine привязан к карте и версии TensorRT — на другой GPU пересобрать")
    print("из того же .onnx. Переносить между машинами имеет смысл только .onnx.")


if __name__ == "__main__":
    main()
