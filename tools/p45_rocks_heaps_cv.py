"""P45: dodatočné filtre na modeloch krížovej validácie po scénach (len nevidené páry, ako P42).

rocks — zero-shot CLIP posúdi výrez každej inštancie („odpad“ proti „kameň, lístie, hlina…“)
        a vyradí inštancie s p(odpad) < t. Skúša sa na nasadenom postprocese aj na postprocese
        s vypnutými plošnými filtrami (P42: tie stoja 71 malých objektov, ale bez nich 363 FP navyše)
        — otázka je, či sémantický filter nahradí plošný. Rozsah: všetky inštancie / len malé
        (plocha <= strop filtra kamienkov, 10000·s).
heaps — veľké inštancie (>= 0.5 % / 2 % snímky) sa zjemnia segmentátorom s promptom boxu
        (SAM 2.1 alebo SAM 3): nahradiť masku / zjednotiť. Pri SAM 3 navyše textový prompt
        („pile of trash“ …) ako nové nálezy.

Prah t sa nevyberá na tých istých pároch: `summarize` vyberie pre každý fold t podľa ostatných
foldov (vnorene) a hlási aj celú mriežku.

    python tools/p45_rocks_heaps_cv.py rocks --out results/p45 --folds 0 --cache-dir results/p42_area/cache
    python tools/p45_rocks_heaps_cv.py heaps --out results/p45 --folds 0 --segmenter sam2.1_b.pt
    python tools/p45_rocks_heaps_cv.py summarize --out results/p45 --summary-mode rocks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_area_filters_cv as p42  # noqa: E402  (nastaví prostredie a sys.path)
from sweep_area_filters_cv import FOLD_SEED, LOOSE  # noqa: E402

sw = p42.sw
from method_scripts.yolo26_seg.config import get_effective_config  # noqa: E402
from method_scripts.yolo26_seg.postprocess import InstancePostprocessor  # noqa: E402
from method_scripts.yolo26_seg.types import _SimpleBoxes, _SimpleMasks, _SimpleResult  # noqa: E402

PP = {
    "base": {},
    "speck_off": {**LOOSE, "reject_low_conf_specks": False},
    "both_off": {**LOOSE, "reject_low_conf_specks": False, "reject_compact_pebbles": False},
}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
LITTER = ["trash", "litter", "garbage", "a plastic bottle", "a plastic bag", "a piece of paper",
          "a drink can", "a cigarette butt", "food packaging", "a piece of plastic", "a glass bottle",
          "a cardboard box", "a piece of cloth", "a styrofoam piece"]
NATURE = ["a rock", "a stone", "pebbles", "gravel", "dry leaves", "a fallen leaf", "a stick",
          "a branch", "bare soil", "grass", "moss", "a shadow", "tree bark", "snow", "a puddle",
          "concrete", "asphalt", "a plant"]
TEMPLATES = ["a photo of {}.", "a close-up photo of {} on the ground.", "{}"]
HEAP_FRAC = [0.005, 0.02]
HEAP_TEXT = ["pile of trash", "garbage heap", "illegal dump", "bulky waste"]


def pairs_by_fold(dataset_root: Path):
    folds = json.load(open(sw._PROJEKT / "results/cv/folds.json", encoding="utf-8"))["folds"]
    pairs, _ = sw.discover_pairs(dataset_root)
    out = {}
    for k, f in enumerate(folds):
        held = set(f["folders"])
        out[k] = [p for p in pairs if str(p["pair_id"]).split("#")[0] in held]
    return out


def postprocess(raw, image, overrides):
    cfg = get_effective_config(None)
    cfg.update(overrides)
    res = InstancePostprocessor(cfg).run(
        _SimpleResult(_SimpleBoxes(raw.boxes.xyxy.copy(), raw.boxes.conf.copy(), raw.boxes.cls.copy()),
                      _SimpleMasks(raw.masks.data.copy())),
        image.shape[:2], image=image)
    return res


def bbox(m):
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class Clip:
    def __init__(self, name, pretrained, device):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.prep = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
        self.model.eval()
        self.device = device
        tok = open_clip.get_tokenizer(name)
        with torch.no_grad():
            feats = []
            for c in LITTER + NATURE:
                t = self.model.encode_text(tok([tp.format(c) for tp in TEMPLATES]).to(device))
                t = t / t.norm(dim=-1, keepdim=True)
                t = t.mean(0)
                feats.append(t / t.norm())
            self.text = torch.stack(feats)

    def p_litter(self, image_bgr, masks):
        from PIL import Image
        if not len(masks):
            return np.zeros(0)
        h, w = image_bgr.shape[:2]
        crops = []
        for m in masks:
            x0, y0, x1, y1 = bbox(m)
            pad = max(16, int(0.2 * max(x1 - x0, y1 - y0)))
            c = image_bgr[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad), ::-1]
            crops.append(self.prep(Image.fromarray(np.ascontiguousarray(c))))
        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops), 64):
                f = self.model.encode_image(self.torch.stack(crops[i:i + 64]).to(self.device))
                f = f / f.norm(dim=-1, keepdim=True)
                p = (100.0 * f @ self.text.T).softmax(-1)
                out.append(p[:, :len(LITTER)].sum(-1).float().cpu().numpy())
        return np.concatenate(out)


def run_rocks(args, k, pairs, model):
    clip = Clip(args.clip, args.clip_pretrained, "cuda" if args.device != "cpu" else "cpu")
    per_pair = {}
    for i, pair in enumerate(pairs, 1):
        pid = str(pair["pair_id"])
        image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        gt = sw.load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
        comps = sw.gt_components(gt)
        cfg = get_effective_config(None)
        raw = sw.load_raw(model, image, pid, "deployed", cfg, args.cache, args.device)
        s = (max(image.shape[:2]) / 1024.0) ** 2
        small_cap = 10000 * s
        rows = {}
        for pp, ov in PP.items():
            inst = sw.instance_masks_at(postprocess(raw, image, ov), gt.shape)
            areas = inst.reshape(len(inst), -1).sum(1) if len(inst) else np.zeros(0)
            p = clip.p_litter(image, inst)
            rows[pp] = p42.score(inst, gt, comps)
            rows[pp]["p_litter"] = [round(float(v), 4) for v in p]
            rows[pp]["area"] = [int(a) for a in areas]
            for scope in ("all", "small"):
                for t in THRESHOLDS:
                    drop = (p < t) & ((areas <= small_cap) if scope == "small" else True)
                    rows[f"{pp}+{scope}{t}"] = p42.score(inst[~drop], gt, comps)
        per_pair[pid] = rows
        print(f"  [{i}/{len(pairs)}] {pid:>14} base {rows['base']['iou']:.3f} both_off {rows['both_off']['iou']:.3f}"
              f" both_off+all0.3 {rows['both_off+all0.3']['iou']:.3f}", flush=True)
    return per_pair


class Segmenter:
    def __init__(self, weights, device):
        from ultralytics import SAM
        self.sam3 = "sam3" in Path(weights).name
        self.model = SAM(weights)
        self.device = device
        self.weights = weights

    def boxes(self, image, boxes):
        if not boxes:
            return []
        r = self.model.predict(image, bboxes=boxes, device=self.device, verbose=False)[0]
        if r.masks is None:
            return [None] * len(boxes)
        return [m.astype(bool) for m in r.masks.data.cpu().numpy()]

    def text(self, image, prompts, conf=0.4):
        if not self.sam3:
            return []
        if getattr(self, "_text_pred", None) is None:  # model 3.4 GB sa načíta raz
            from ultralytics.models.sam import SAM3SemanticPredictor
            self._text_pred = SAM3SemanticPredictor(overrides=dict(
                conf=conf, task="segment", mode="predict", model=self.weights, imgsz=1008,
                save=False, verbose=False))
        pred = self._text_pred
        pred.set_image(image)
        r = pred(text=prompts)[0]
        if r.masks is None:
            return []
        return [m.astype(bool) for m in r.masks.data.cpu().numpy()]


def resize_to(m, shape):
    if m.shape == tuple(shape):
        return m
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def run_heaps(args, k, pairs, model):
    seg = Segmenter(args.segmenter, args.device)
    per_pair = {}
    for i, pair in enumerate(pairs, 1):
        pid = str(pair["pair_id"])
        image = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        gt = sw.load_gt(Path(pair["ground_truth_mask_path"]), image.shape[:2])
        comps = sw.gt_components(gt)
        raw = sw.load_raw(model, image, pid, "deployed", get_effective_config(None), args.cache, args.device)
        inst = sw.instance_masks_at(postprocess(raw, image, {}), gt.shape)
        n_px = gt.shape[0] * gt.shape[1]
        areas = inst.reshape(len(inst), -1).sum(1) if len(inst) else np.zeros(0)
        big = [j for j in range(len(inst)) if areas[j] >= min(HEAP_FRAC) * n_px]
        sam = dict(zip(big, seg.boxes(image, [list(bbox(inst[j])) for j in big])))
        rows = {"base": p42.score(inst, gt, comps)}
        gt_big = max((np.count_nonzero(c) for _, _, c in comps), default=0) / n_px
        rows["base"]["gt_max_frac"] = round(gt_big, 5)
        for frac in HEAP_FRAC:
            for how in ("replace", "union"):
                new = inst.copy()
                for j in big:
                    if areas[j] < frac * n_px or sam.get(j) is None:
                        continue
                    sm = resize_to(sam[j], gt.shape)
                    new[j] = sm if how == "replace" else (new[j] | sm)
                rows[f"{how}{frac}"] = p42.score(new, gt, comps)
        if seg.sam3:
            extra = [resize_to(m, gt.shape) for m in seg.text(image, HEAP_TEXT)]
            for frac in HEAP_FRAC:
                add = [m for m in extra if m.sum() >= frac * n_px]
                stack = np.concatenate([inst, np.array(add)]) if add else inst
                rows[f"text{frac}"] = p42.score(stack, gt, comps)
        per_pair[pid] = rows
        print(f"  [{i}/{len(pairs)}] {pid:>14} base {rows['base']['iou']:.3f} replace0.005 "
              f"{rows['replace0.005']['iou']:.3f} big={len(big)} gt_max={gt_big:.3f}", flush=True)
    return per_pair


def summarize(args):
    data = {}
    for f in sorted(args.out.glob(f"{args.mode}_{args.tag}fold*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        data[d["fold"]] = d["per_pair"]
    variants = list(next(iter(next(iter(data.values())).values())))
    allp = [(k, pid, r) for k, pp in data.items() for pid, r in pp.items()]
    base_key = "base"

    def agg(name, rows):
        iou = np.mean([r[name]["iou"] for r in rows])
        return iou, sum(r[name].get("small_hit30", 0) for r in rows), sum(r[name]["fp"] for r in rows), \
            sum(r[name]["hit30"] for r in rows)

    rows = [r for _, _, r in allp]
    print(f"párov {len(rows)} | foldy {sorted(data)}")
    print(f"{'variant':<22} {'IoU':>7} {'Δ':>7} {'hit30':>6} {'small':>6} {'FP':>5}")
    out = {}
    b = agg(base_key, rows)[0]
    for v in variants:
        iou, sm, fp, hit = agg(v, rows)
        out[v] = {"iou": iou, "small_hit30": sm, "fp": fp, "hit30": hit}
        print(f"{v:<22} {iou:>7.4f} {iou - b:>+7.4f} {hit:>6} {sm:>6} {fp:>5}")
    # vnorený výber prahu: rodina = všetko pred posledným číslom
    import re
    fams = {}
    for v in variants:
        m = re.match(r"^(.*?)(\d+(?:\.\d+)?)$", v)
        if m and "+" in v or (m and args.mode == "heaps" and v != "base"):
            fams.setdefault(m.group(1), []).append(v)
    nested = {}
    for fam, vs in fams.items():
        per = []
        for k in data:
            other = [r for kk, _, r in allp if kk != k]
            best = max(vs, key=lambda v: np.mean([r[v]["iou"] for r in other]))
            per += [(r[best]["iou"], r[base_key]["iou"], best) for kk, _, r in allp if kk == k]
        d = np.array([a - c for a, c, _ in per])
        try:
            from scipy.stats import wilcoxon
            p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d) else 1.0
        except Exception:
            p = float("nan")
        nested[fam] = {"iou": float(np.mean([a for a, _, _ in per])), "delta": float(d.mean()),
                       "better": int((d > 1e-4).sum()), "worse": int((d < -1e-4).sum()), "p": p,
                       "chosen": sorted({c for _, _, c in per})}
        print(f"vnorene {fam:<18} IoU {nested[fam]['iou']:.4f} Δ {d.mean():+.4f} "
              f"{nested[fam]['better']}/{nested[fam]['worse']} p {p:.3f} prahy {nested[fam]['chosen']}")
    (args.out / f"summary_{args.mode}_{args.tag}.json").write_text(
        json.dumps({"grid": out, "nested": nested}, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["rocks", "heaps", "summarize"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--weights-dir", type=Path, default=sw._PROJEKT / "weights")
    ap.add_argument("--dataset-root", type=Path, default=sw.DEFAULT_DATASET_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=None, help="koreň keše surových predikcií (P42)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clip", default="ViT-L-14-quickgelu")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--segmenter", default="sam2.1_b.pt")
    ap.add_argument("--tag", default="", help="prípona výstupu (napr. sam3_)")
    ap.add_argument("--summary-mode", dest="smode", default=None)
    ap.add_argument("--max-pairs", type=int, default=None, help="len na skúšku")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        args.mode = args.smode or "rocks"
        return summarize(args)
    sw.PREDICT_VARIANTS["deployed"] = {}
    by_fold = pairs_by_fold(args.dataset_root)
    for k in args.folds:
        w = args.weights_dir / f"p27_cv_fold{k}_p16full_s{FOLD_SEED[k]}_best.pt"
        args.cache = (args.cache_dir or args.out / "cache") / w.stem
        model = sw._LazyModel(w)
        print(f"===== {args.mode} fold {k}: {len(by_fold[k])} párov | {w.name}", flush=True)
        fn = run_rocks if args.mode == "rocks" else run_heaps
        per_pair = fn(args, k, by_fold[k][: args.max_pairs], model)
        (args.out / f"{args.mode}_{args.tag}fold{k}.json").write_text(
            json.dumps({"fold": k, "weights": str(w), "per_pair": per_pair}, ensure_ascii=False),
            encoding="utf-8")


if __name__ == "__main__":
    main()
