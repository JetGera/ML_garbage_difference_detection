"""P46: diagnostika objemného odpadu — zachránila by druhá vetva s otvoreným slovníkom
upratovania, ktoré kontrola prítomnosti odpadu zastavila, bez prijatia podvrhov?

GroundingDINO (IDEA-Research/grounding-dino-base, bez dotrénovania) s textovými dotazmi na
nábytok a objemný odpad beží na snímke „pred“ aj „po“ každej dvojice populácie verdiktu
(`results/freeze/verdict/signals_p16full0.json`, filtrovaná ako v kap. 8). Ukladá sa pre každú
snímku zoznam boxov (skóre, štítok, podiel plochy); pravidlo a prahy sa vyhodnocujú až lokálne
(`--analyze`), takže sa z výsledku nič nevyberá na skúšaných dvojiciach pred behom.

Pravidlo záchrany (vopred): pred má box so skóre >= t a plochou >= a snímky a po nemá box
toho istého štítka so skóre >= t (alebo s plochou < 30 % pôvodnej). Mriežka t × a sa hlási celá.

    python tools/p46_bulky_diag.py --signals .../signals_p16full0.json --out results/p46/boxes.json
    python tools/p46_bulky_diag.py --analyze results/p46/boxes.json --signals results/freeze/verdict/signals_p16full0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "tools"))

PROMPTS = ["sofa", "couch", "mattress", "carpet", "rug", "furniture", "cabinet", "wardrobe",
           "chair", "wooden boards", "pile of furniture", "bulky waste", "pile of junk"]
MODEL = "IDEA-Research/grounding-dino-base"
T_GRID = [0.30, 0.35, 0.40, 0.50]
A_GRID = [0.0, 0.01, 0.05]


def population(signals: Path):
    from hybrid_population import NEG_KINDS, photo_population
    recs = json.loads(signals.read_text(encoding="utf-8"))
    pop, _, _ = photo_population(recs)
    return [r for r in pop if r.get("signals") and not r.get("error")
            and (r["kind"] == "cleaned" or r["kind"] in NEG_KINDS)]


def detect(paths, out: Path, device: str):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
    text = ". ".join(PROMPTS) + "."
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for i, p in enumerate(paths, 1):
        if p in done:
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((1600, 1600))
        inputs = proc(images=im, text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**inputs)
        kw = dict(target_sizes=[im.size[::-1]], text_threshold=0.25)
        try:
            r = proc.post_process_grounded_object_detection(o, inputs.input_ids, threshold=0.25, **kw)[0]
        except TypeError:
            r = proc.post_process_grounded_object_detection(o, inputs.input_ids, box_threshold=0.25, **kw)[0]
        W, H = im.size
        labels = r.get("text_labels", r.get("labels"))
        boxes = []
        for s, lab, b in zip(r["scores"].tolist(), labels, r["boxes"].tolist()):
            x0, y0, x1, y1 = b
            boxes.append({"score": round(s, 4), "label": str(lab),
                          "frac": round(max(0, x1 - x0) * max(0, y1 - y0) / (W * H), 5)})
        done[p] = boxes
        print(f"[{i}/{len(paths)}] {Path(p).parent.name}/{Path(p).name}: "
              f"{[(b['label'], b['score']) for b in boxes[:4]]}", flush=True)
        if i % 20 == 0:
            out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")


def fires(before, after, t, a):
    for b in before:
        if b["score"] < t or b["frac"] < a:
            continue
        same = [x for x in after if x["label"] == b["label"] and x["score"] >= t]
        if not same or max(x["frac"] for x in same) < 0.3 * b["frac"]:
            return True
    return False


def analyze(boxes_path: Path, signals: Path, path_map: list[str]):
    from launcher.hybrid_fusion import fuse
    boxes = json.loads(boxes_path.read_text(encoding="utf-8"))

    def look(p):
        for src, dst in (m.split("=", 1) for m in path_map):
            p = p.replace(src, dst)
        return boxes.get(p, [])

    pop = population(signals)
    print(f"dvojíc {len(pop)}")
    for t in T_GRID:
        for a in A_GRID:
            rescued, still, fakes_rule, fakes_admitted, honest_fire = [], [], [], [], 0
            for r in pop:
                fr = fuse(r["signals"])
                f = fires(look(r["before"]), look(r["after"]), t, a)
                if r["kind"] == "cleaned":
                    honest_fire += f
                    if fr.no_evidence:
                        (rescued if f else still).append(r["id"])
                else:
                    if f:
                        fakes_rule.append(r["id"])
                        if fr.no_evidence:   # podvrh, ktorý dnes zastaví len táto kontrola
                            fakes_admitted.append(r["id"])
            print(f"t {t:.2f} a {a:.2f}: zachránené {len(rescued)}/{len(rescued) + len(still)} {rescued} | "
                  f"podvrhy s pravidlom {len(fakes_rule)} (z nich dnes zastavené len prítomnosťou: "
                  f"{fakes_admitted}) | poctivé s pravidlom {honest_fire}")
    print("\nnajvyššie skóre pred / po pri zastavených upratovaniach a podvrhoch:")
    for r in pop:
        fr = fuse(r["signals"])
        if (r["kind"] == "cleaned" and fr.no_evidence) or r["kind"] != "cleaned":
            b, af = look(r["before"]), look(r["after"])
            top = lambda xs: max(xs, key=lambda x: x["score"]) if xs else None  # noqa: E731
            tb, ta = top(b), top(af)
            print(f"  {r['id']:<24} {r['kind']:<22} pred {tb and (tb['label'], tb['score'], tb['frac'])}"
                  f"  po {ta and (ta['label'], ta['score'], ta['frac'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signals", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--path-map", nargs="*", default=[], help="náhrada predpony ciest src=dst")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.analyze:
        return analyze(args.analyze, args.signals, args.path_map)
    pop = population(args.signals)
    paths = sorted({r[k] for r in pop for k in ("before", "after")})
    print(f"dvojíc {len(pop)}, snímok {len(paths)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    detect(paths, args.out, args.device)


if __name__ == "__main__":
    main()
