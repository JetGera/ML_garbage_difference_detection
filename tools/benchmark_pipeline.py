"""Meranie CELÉHO pipeline na pár: relevantnosť -> zhoda scén -> detektor -> verdikt.

Opakuje poradie a zloženie `api/server.py::analyze_pair`, ale bez HTTP a bez nahrávania súborov,
aby sa merali práve výpočty. Vypisuje rozpis po etapách — to je rozpočet času
pre cieľ «≤ 3 s na pár».

    python tools/benchmark_pipeline.py --pairs-root <Dataset/!masks_for_training> --limit 8
        python tools/benchmark_pipeline.py --pairs-root ... --no-artifacts   # bez zápisu obrázkov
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
    """Meria jednu etapu; uchováva všetky behy pre medián."""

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
    ap.add_argument("--warmup", type=int, default=1, help="behov na zahriatie (nepočítajú sa)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-artifacts", action="store_true",
                    help="nezapisovať obrázky na disk (meranie čistých výpočtov)")
    ap.add_argument("--method", default=None,
                    help="metóda pipeline: yolo26_seg (detektor) alebo hybrid (YOLO+dirty+CLIP+anti-tamper). "
                         "Predvolene sa berie METHOD_ID z api/.env")
    ap.add_argument("--min-side", type=int, default=1600,
                    help="brať iba scény s touto stranou a väčšou (1600 = prah dlaždicovania); 0 = všetky")
    args = ap.parse_args()

    from extract_method_metrics import discover_pairs
    from runners import create_runner
    from api.config import load_config
    from api.verdict import build_pair_verdict

    pairs, _ = discover_pairs(args.pairs_root)
    # Poradie párov je lexikografické a prvé z nich sú malé scény (521-1440 px),
    # kde sa dlaždicovanie vôbec nezapína. Meranie na nich by ukázalo 226 ms a zavádzalo:
    # ťažký prípad je 12-Mpx snímka s 15 dlaždicami. Z 52 scén je veľkých 35.
    if args.min_side > 0:
        import cv2 as _cv
        keep = []
        for p in pairs:
            im = _cv.imread(p["before_path"])
            if im is not None and max(im.shape[:2]) >= args.min_side:
                keep.append(p)
        print("scén s dlhšou stranou >= %d: %d z %d" % (args.min_side, len(keep), len(pairs)))
        pairs = keep
    pairs = pairs[: args.limit + args.warmup]
    if not pairs:
        raise SystemExit("páry sa nenašli")

    cfg = load_config()
    print("=== CELÝ PIPELINE, %d párov (+%d na zahriatie) ===" % (args.limit, args.warmup))
    print("zariadenie: %s | zápis artefaktov: %s" % (
        args.device, "nie" if args.no_artifacts else "áno"))

    # Komponenty sú tie isté a v rovnakom poradí ako v api/server.py::analyze_pair.
    t_load = Stage("načítanie modelov")
    with t_load:
        # Rovnaké továrne ako v api/server.py — inak meranie neodráža produkciu.
        try:
            from api.server import get_relevance_gate, get_scene_matcher  # type: ignore
            gate, matcher = get_relevance_gate(), get_scene_matcher()
        except Exception as exc:
            print("POZOR: brány sa nenačítali (%s: %s) — meranie bude neúplné"
                  % (type(exc).__name__, str(exc)[:80]))
            gate = matcher = None
        print("  relevantnosť: %s | zhoda scén: %s" % (
            "je" if gate is not None else "NIE", "je" if matcher is not None else "NIE"))
        method = args.method or cfg.method_id
        runner = create_runner(method, device=args.device)
        print("  metóda pipeline: %s" % method)

    if args.no_artifacts:
        # Zápis piatich PNG (dve z nich 4032x3024) stojí ~1.3 s na pár a potrebuje ho iba eval_cv.
        import utils.io_utils as io_utils  # type: ignore
        io_utils.write_image = lambda path, image: None
        try:
            import method_scripts.yolo26_seg.runner as yr  # type: ignore
            yr.write_image = lambda path, image: None
        except Exception:
            pass

    st = {n: Stage(n) for n in ("relevantnosť", "zhoda scén", "detektor", "verdikt")}
    totals: list[float] = []

    # Špičková VRAM je určujúce obmedzenie cieľového stroja (8 GB), nie čas.
    # Bez tohto čísla sa nedá povedať, či konfigurácia na notebooku vôbec pobeží.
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
            with st["relevantnosť"] if not warm else Stage("_"):
                try:
                    gate.check_pair(before, after)
                except Exception:
                    pass
        if matcher is not None:
            with st["zhoda scén"] if not warm else Stage("_"):
                try:
                    matcher.match(before, after)
                except Exception:
                    pass
        with st["detektor"] if not warm else Stage("_"):
            result = runner.analyze(before, after)
        with st["verdikt"] if not warm else Stage("_"):
            build_pair_verdict(result, cfg, pair_index=0)

        total = (time.perf_counter() - t0) * 1000.0
        if not warm:
            totals.append(total)
        print("  [%2d/%d] %-10s %s%.0f ms" % (
            i + 1, len(pairs), p["pair_id"], "(zahriatie) " if warm else "", total))

    print()
    print("načítanie modelov (jednorazovo): %.0f ms" % t_load.median)
    print()
    print("%-20s %10s %10s" % ("etapa", "medián", "podiel"))
    print("-" * 42)
    med_total = statistics.median(totals) if totals else 1.0
    for name in ("relevantnosť", "zhoda scén", "detektor", "verdikt"):
        m = st[name].median
        if m:
            print("%-20s %8.0f ms %8.0f %%" % (name, m, 100 * m / med_total))
    print("-" * 42)
    print("%-20s %8.0f ms" % ("SPOLU medián", med_total))
    if totals:
        print("%-20s %8.0f ms" % ("minimum", min(totals)))
        print("%-20s %8.0f ms" % ("maximum", max(totals)))
    print()
    print("CIEĽ: <= 3000 ms -> %s" % ("DOSIAHNUTÝ" if med_total <= 3000 else
                                      "NEDOSIAHNUTÝ, treba ubrať %.0f ms" % (med_total - 3000)))
    if _cuda:
        peak_alloc = _torch.cuda.max_memory_allocated() / 2**30
        peak_res = _torch.cuda.max_memory_reserved() / 2**30
        total = _torch.cuda.get_device_properties(0).total_memory / 2**30
        print()
        print("VRAM špička: obsadené %.2f GB, rezervované %.2f GB z %.1f GB (%s)"
              % (peak_alloc, peak_res, total, _torch.cuda.get_device_name(0)))
        # Rezervu počítame podľa rezervovanej pamäte: práve tú drží alokátor
        # pre seba a práve ona naráža na limit pri ďalšej veľkej snímke.
        print("PAMÄŤ 8 GB: %s (rezervované %.2f GB)"
              % ("vojde sa" if peak_res < 7.0 else "NA HRANE alebo sa nevojde", peak_res))


if __name__ == "__main__":
    main()
