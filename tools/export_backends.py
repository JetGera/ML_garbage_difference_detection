"""Export váh detektora do prenosného ONNX a do TensorRT engine pre konkrétnu kartu.

Prečo dva formáty, a nie jeden:
    ONNX   — prenosný medzi strojmi a verziami ovládača. Dá sa odviezť
                      z klastra na notebook s 8 GB VRAM.
    engine — TensorRT, zostavuje sa PRE KONKRÉTNU kartu a verziu TensorRT. Engine
                      zostavený na H200 sa na RTX 4060 nespustí: treba ho prebudovať
                      lokálne z toho istého ONNX. Preto je na klastri potrebný iba pre
                      tabuľku «model x backend x čas x IoU» v kapitole o optimalizácii.

Dva parametre, bez ktorých engine na našich dátach ticho nefunguje:
    dynamic=True — pipeline posiela dlaždice po dávkach `tile_batch_size` a posledná
                                  dávka je takmer vždy neúplná;
    batch=N      — horná hranica dávky v profile enginu. Bez nej sa profil stavia
                                  pre jeden obrázok a VŠETKY scény s dlaždicovaním padajú na IndexError,
                                  kým malé prejdú — chyba vyzerá ako «funguje cez raz».

    python tools/export_backends.py --weights weights/p2_c6_s1_best.pt --formats onnx engine
        python tools/export_backends.py --weights ... --formats onnx --no-half   # pre CPU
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
    return "%.1f MB" % mb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--formats", nargs="+", default=["onnx"],
                    choices=["onnx", "engine", "torchscript"])
    ap.add_argument("--imgsz", type=int, default=1280, help="rovná sa tile_size pipeline")
    ap.add_argument("--no-half", action="store_true", help="fp32 namiesto fp16")
    ap.add_argument("--no-dynamic", action="store_true",
                    help="fixná dávka (neúplná dávka dlaždíc potom padne)")
    ap.add_argument("--workspace", type=int, default=8, help="GB na zostavenie TensorRT")
    ap.add_argument("--batch", type=int, default=4,
                    help="maximálna dávka v profile enginu; musí byť NIE MENEJ ako "
                         "tile_batch_size pipeline, inak dlaždice padajú dávkou")
    args = ap.parse_args()

    if not args.weights.exists():
        raise SystemExit("súbor váh neexistuje: %s" % args.weights)

    from ultralytics import YOLO

    half = not args.no_half
    dynamic = not args.no_dynamic

    print("=" * 70)
    print("EXPORT %s" % args.weights.name)
    print("  imgsz=%d  half=%s  dynamic=%s  batch=%d" % (args.imgsz, half, dynamic, args.batch))
    print("=" * 70)

    results: list[tuple[str, str, str, str]] = []
    for fmt in args.formats:
        print()
        print("--- %s ---" % fmt)
        # Model sa načíta znova pre každý formát: export mení stav
        # (Ultralytics nahrádza modul exportovaným), a druhý export
        # z toho istého objektu vydá už skonvertovanú sieť.
        model = YOLO(str(args.weights))
        t0 = time.perf_counter()
        try:
            kwargs: dict = {
                "format": fmt,
                "imgsz": args.imgsz,
                "half": half,
                "dynamic": dynamic,
                "simplify": True,
                # Profil enginu sa zadáva pri zostavení. Meranie 17.09.2026: engine
                # zostavený bez batch prijímal iba jeden obrázok naraz a
                # VŠETKÝCH 38 scén s dlaždicovaním padalo na IndexError, kým 17 malých (bez
                # dlaždicovania) prešlo. dynamic=True to nepokrýva — treba
                # explicitnú hornú hranicu dávky.
                "batch": args.batch,
            }
            if fmt == "engine":
                kwargs["workspace"] = args.workspace
            out = model.export(**kwargs)
            elapsed = time.perf_counter() - t0
            out_path = Path(str(out))
            print("hotovo za %.0f s -> %s (%s)" % (elapsed, out_path, human_size(out_path)))
            results.append((fmt, str(out_path), human_size(out_path), "%.0f s" % elapsed))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print("CHYBA po %.0f s: %s: %s" % (elapsed, type(exc).__name__, exc))
            results.append((fmt, "—", "—", "chyba: %s" % type(exc).__name__))

    print()
    print("%-12s %-46s %10s %10s" % ("formát", "súbor", "veľkosť", "zostavenie"))
    print("-" * 82)
    for fmt, path, size, took in results:
        print("%-12s %-46s %10s %10s" % (fmt, Path(path).name if path != "—" else "—", size, took))
    print()
    print("Engine .engine je viazaný na kartu a verziu TensorRT — na inom GPU prebudovať")
    print("z toho istého .onnx. Prenášať medzi strojmi má zmysel iba .onnx.")


if __name__ == "__main__":
    main()
