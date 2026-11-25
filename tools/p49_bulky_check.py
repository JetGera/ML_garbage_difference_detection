"""P49: kontrola druhej vetvy pre objemný odpad z P46 — zapísané PRED behom.

Vetva: ak kontrola prítomnosti odpadu zamietne dvojicu, ale otvorený detektor nájde na snímke „pred“
objemný odpad (box so skóre >= T), ktorý na snímke „po“ chýba (žiadny box toho istého štítka >= T,
alebo s plochou < 30 %), brána sa obíde a rozhodne zvyšok fúzie.

Pevné pred behom: GroundingDINO, dotazy z P46, T = 0.30, a = 0. Pre SAM 3 (textové prompty, rovnaké
dotazy) sa prah z P46 nedá preniesť — hlási sa celá mriežka, len ako replikácia.

Dve otázky:
  1. Záťaž: dvojice „čisto → čisto“ z tej istej scény (dve rôzne snímky „po“ poctivého upratania,
     scény s viacerými snímkami „po“). Vystrelí vetva? Každé vystrelenie je horná hranica prijatého
     podvrhu typu „miesto už bolo čisté“ (fúzia môže ešte zamietnuť, tu sa nepočíta).
  2. Replikácia: zachráni SAM 3 tie isté upratovania (clean_extra_57, 59) a pri akom prahu?

    python tools/p49_bulky_check.py detect --backend gdino --signals S.json --out boxes_gdino.json
    python tools/p49_bulky_check.py detect --backend sam3 --signals S.json --out boxes_sam3.json --sam3 sam3.pt
    python tools/p49_bulky_check.py analyze --signals S.json --gdino boxes_gdino.json --sam3-boxes boxes_sam3.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))
import p46_bulky_diag as p46  # noqa: E402

T_FIXED = 0.30
IMG = re.compile(r"\.(jpe?g|png)$", re.I)


def stress_pairs(pop) -> list[tuple[str, str, str]]:
    """(id, pred, po) — dvojice rôznych snímok „po“ z priečinkov poctivých upratovaní."""
    folders = sorted({str(Path(r["before"]).parent) for r in pop if r["kind"] == "cleaned"})
    out = []
    for f in folders:
        afters = sorted(p for p in Path(f).iterdir() if IMG.search(p.name) and p.name.lower().startswith("after"))
        for i in range(len(afters)):  # všetky usporiadané dvojice: pravidlo nie je symetrické
            for j in range(len(afters)):
                if i != j:
                    out.append((f"stress_{Path(f).name}_{i}{j}", str(afters[i]), str(afters[j])))
    return out


def detect_sam3(paths, out: Path, weights: str):
    from PIL import Image
    from ultralytics.models.sam import SAM3SemanticPredictor
    pred = SAM3SemanticPredictor(overrides=dict(conf=0.10, task="segment", mode="predict", model=weights,
                                                imgsz=1008, save=False, verbose=False))
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for i, p in enumerate(paths, 1):
        if p in done:
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((1600, 1600))
        import numpy as np
        arr = np.asarray(im)[:, :, ::-1].copy()
        pred.set_image(arr)
        r = pred(text=p46.PROMPTS)[0]
        boxes = []
        if r.boxes is not None and len(r.boxes):
            H, W = arr.shape[:2]
            for s, c, b in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()):
                boxes.append({"score": round(s, 4), "label": p46.PROMPTS[int(c)],
                              "frac": round(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / (W * H), 5)})
        done[p] = boxes
        print(f"[{i}/{len(paths)}] {Path(p).parent.name}/{Path(p).name}: "
              f"{sorted(((b['label'], b['score']) for b in boxes), key=lambda x: -x[1])[:3]}", flush=True)
        if i % 20 == 0:
            out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")


def rescue(pop, boxes, t, path_map):
    """Fúzia s obídenou bránou pre dvojice, ktoré brána prítomnosti zamietla a pravidlo vystrelí."""
    import launcher.hybrid_fusion as hf

    def look(p):
        for m in path_map:
            src, dst = m.split("=", 1)
            p = p.replace(src, dst)
        return boxes.get(p, [])

    orig = hf.before_evidence_credible
    saved, admitted = [], []
    for r in pop:
        if not hf.fuse(r["signals"]).no_evidence:
            continue
        if not p46.fires(look(r["before"]), look(r["after"]), t, 0.0):
            continue
        hf.before_evidence_credible = lambda *a, **k: True
        try:
            v = hf.fuse(r["signals"]).verdict
        finally:
            hf.before_evidence_credible = orig
        if v == "cleaned":
            (saved if r["kind"] == "cleaned" else admitted).append(r["id"])
    return saved, admitted


def analyze(args):
    pop = p46.population(args.signals)
    stress = stress_pairs_from(args)
    print(f"populácia {len(pop)}, záťažové dvojice „čisto → čisto“ {len(stress)}\n")
    for name, path in (("gdino", args.gdino), ("sam3", args.sam3_boxes)):
        if not path:
            continue
        boxes = json.loads(Path(path).read_text(encoding="utf-8"))
        grid = [T_FIXED] if name == "gdino" else [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        if name == "gdino":
            grid = [0.28, 0.30, 0.32, 0.35]
        for t in grid:
            saved, admitted = rescue(pop, boxes, t, args.path_map)
            fired = [sid for sid, b, a in stress if p46.fires(boxes.get(b, []), boxes.get(a, []), t, 0.0)]
            tag = "  <- pevný prah" if name == "gdino" and t == T_FIXED else ""
            print(f"{name} T {t:.2f}: zachránené {saved} | prijaté podvrhy {admitted} | "
                  f"záťaž vystrelí {len(fired)}/{len(stress)} {fired}{tag}")
        print()


def stress_pairs_from(args):
    return [tuple(x) for x in json.loads(Path(args.stress).read_text(encoding="utf-8"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["detect", "analyze"])
    ap.add_argument("--signals", type=Path, required=True)
    ap.add_argument("--backend", choices=["gdino", "sam3"], default="gdino")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sam3", default="sam3.pt")
    ap.add_argument("--stress", type=Path, help="JSON so záťažovými dvojicami (detect ho zapíše vedľa --out)")
    ap.add_argument("--gdino")
    ap.add_argument("--sam3-boxes")
    ap.add_argument("--path-map", nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.mode == "analyze":
        return analyze(args)
    pop = p46.population(args.signals)
    stress = stress_pairs(pop)
    (args.out.parent / "stress_pairs.json").write_text(json.dumps(stress, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    paths = sorted({r[k] for r in pop for k in ("before", "after")} | {p for _, b, a in stress for p in (b, a)})
    print(f"dvojíc {len(pop)}, záťažových {len(stress)}, snímok {len(paths)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.backend == "gdino":
        p46.detect(paths, args.out, args.device)
    else:
        detect_sam3(paths, args.out, args.sam3)


if __name__ == "__main__":
    main()
