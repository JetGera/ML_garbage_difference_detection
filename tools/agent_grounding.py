"""P40c: vie multimodálny model ukázať, KDE je odpad? Rámiky Qwen-VL proti ručným maskám.

Agent dáva verdikt textom; aplikácia ukazuje „čo bolo a čo zmizlo“ maskami YOLO26-seg.
Qwen-VL vie vrátiť obdĺžniky objektov (grounding). Tu sa meria, ako dobre ich kreslí na našom
odpade: fotografia „pred“ každého z 55 anotovaných párov (Dataset/!masks_for_training) proti
ručnej maske a proti YOLO26-seg modelu foldu, ktorý scénu pri učení nevidel (P27/P28).

Tri kroky:

    # lokálne (projekt-base): obrázky 1280 px, ručné masky, masky YOLO podľa foldu
    python tools/agent_grounding.py prepare
    # na PERUN pri bežiacom vLLM (jobs/p40b_robust.sh, jobs/p40c_qwen7b.sh)
    python tools/agent_grounding.py query --model openai:qwen3vl32b@http://localhost:8000 --coords rel1000
    python tools/agent_grounding.py query --model openai:qwen25vl7b@http://localhost:8000 --coords abs28
    # lokálne: metriky
    python tools/agent_grounding.py eval

Súradnice: Qwen3-VL vracia relatívne 0–1000, Qwen2.5-VL absolútne pixely obrázka po
zmenšení procesorom na násobky 28 (`abs28`).

Metriky na fotografii „pred“ (rozlíšenie 1280 px, obe metódy rovnako):
  - region IoU: zjednotenie predikovaných obdĺžnikov proti zjednoteniu obdĺžnikov komponentov
    ručnej masky — necitlivé na to, či hromadu metóda označí jedným rámikom alebo desiatimi;
  - pixel recall: podiel pixelov ručnej masky vo vnútri niektorého rámika;
  - hit precision: podiel rámikov, ktorých aspoň 5 % plochy tvorí odpad podľa ručnej masky;
  - F1 pri IoU 0.3 a 0.5: párovanie rámik ↔ komponent ručnej masky jedna k jednej.
Komponenty (aj pre masku YOLO): spojenie dilatáciou o 1 % uhlopriečky, menšie ako 0.05 %
plochy sa zahodia. Na fotografii „po“ ručná maska nie je, hlási sa len počet rámikov.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJEKT))
OUT = PROJEKT / "results" / "agent" / "grounding"
FOLDS = PROJEKT / "results" / "cv" / "folds.json"
MAX_SIDE = 1280

PROMPT = (
    "Locate every piece of litter or waste in this photo: plastic, bottles, cans, paper, bags, "
    "packaging, cigarette butts, textiles, bulky waste, construction rubble, dumped piles. "
    "Do not mark natural objects (leaves, branches, stones, soil) or things that are clearly in "
    "use (parked cars, bins, buildings). Give one box per item, or one box per pile when items "
    "touch. If there is no litter, return an empty list. Answer only with JSON: "
    '{"litter": [{"bbox_2d": [x1, y1, x2, y2], "label": "short name"}]}'
)


def safe(pair_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", pair_id)


def fold_of(pair_id: str) -> int:
    folder = pair_id.split("#", 1)[0]
    for fold in json.loads(FOLDS.read_text(encoding="utf-8"))["folds"]:
        if folder in fold["folders"]:
            return int(fold["fold"])
    raise KeyError(pair_id)


# ---------------------------------------------------------------- prepare (lokálne)

def _resize(image, interpolation):
    import cv2
    h, w = image.shape[:2]
    scale = min(MAX_SIDE / max(h, w), 1.0)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interpolation)


def _binary(path) -> "np.ndarray | None":
    import cv2
    # Ako tools/eval_cv._load_mask: odtiene sivej > 0. Ručné masky sú RGBA s plnou alfou —
    # prvá verzia brala alfu a z masky bol celý obrázok (oprava 10.11.2026, len lokálne gt/).
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 0).astype("uint8") * 255


def rebuild_gt() -> None:
    """Prepíše gt/ z originálov podľa manifestu (bez detektora)."""
    import cv2
    sys.path.insert(0, str(PROJEKT / "metrics"))
    sys.path.insert(0, str(PROJEKT / "launcher"))
    from extract_method_metrics import discover_pairs  # noqa: E402
    manifest = {r["id"]: r for r in json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))}
    for pair in discover_pairs()[0]:
        rec = manifest[pair["pair_id"]]
        gt = _binary(pair["ground_truth_mask_path"])
        # INTER_AREA + > 0: drobné predmety (ohorky, pár 19) pri zmenšení na 1280 px nezmiznú
        gt = cv2.resize(gt, tuple(rec["size_before"]), interpolation=cv2.INTER_AREA)
        gt = (gt > 0).astype("uint8") * 255
        cv2.imwrite(str(OUT / "gt" / f"{rec['name']}.png"), gt)
        print(f"  {pair['pair_id']:<10} gt {(gt > 0).mean() * 100:5.1f} %")


def _shrink(mask, disp):
    """Maska na rozmer zobrazenej fotografie; INTER_AREA + > 0, aby drobné predmety nezmizli."""
    import cv2
    mask = cv2.resize(mask, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_AREA)
    return (mask > 0).astype("uint8") * 255


def prepare_fold(fold: int) -> None:
    """Beží v samostatnom procese: YOLO26_SEG_WEIGHTS sa číta pri importe konfigurácie."""
    import cv2
    from tools.agent_judge.split import fold_weights
    os.environ["YOLO26_SEG_WEIGHTS"] = str(fold_weights(fold))
    sys.path.insert(0, str(PROJEKT / "launcher"))
    sys.path.insert(0, str(PROJEKT / "metrics"))
    from extract_method_metrics import discover_pairs  # noqa: E402
    from launcher.runners import create_runner  # noqa: E402

    pairs = [p for p in discover_pairs()[0] if fold_of(p["pair_id"]) == fold]
    print(f"fold {fold}: {len(pairs)} párov | {fold_weights(fold).name}", flush=True)
    yolo = create_runner("yolo26_seg", device="auto")
    for d in ("images", "gt", "yolo"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    records = []
    for pair in pairs:
        pid, name = pair["pair_id"], safe(pair["pair_id"])
        before = cv2.imread(str(pair["before_path"]), cv2.IMREAD_COLOR)
        after = cv2.imread(str(pair["after_path"]), cv2.IMREAD_COLOR)
        b_disp, a_disp = _resize(before, cv2.INTER_AREA), _resize(after, cv2.INTER_AREA)
        cv2.imwrite(str(OUT / "images" / f"{name}_before.jpg"), b_disp, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / "images" / f"{name}_after.jpg"), a_disp, [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt = _shrink(_binary(pair["ground_truth_mask_path"]), b_disp)
        cv2.imwrite(str(OUT / "gt" / f"{name}.png"), gt)

        result = yolo.analyze(Path(pair["before_path"]), Path(pair["after_path"]))
        for side, disp in (("before", b_disp), ("after", a_disp)):
            path = result.artifacts.get(f"{side}_masks")
            mask = _binary(path) if path else None
            if mask is None:
                mask = __import__("numpy").zeros(disp.shape[:2], "uint8")
            mask = _shrink(mask, disp)
            cv2.imwrite(str(OUT / "yolo" / f"{name}_{side}.png"), mask)
        preview = result.artifacts.get("preview")
        if preview:
            import shutil
            shutil.rmtree(Path(preview).parent, ignore_errors=True)
        records.append({"id": pid, "name": name, "fold": fold, "weights": fold_weights(fold).name,
                        "size_before": [b_disp.shape[1], b_disp.shape[0]],
                        "size_after": [a_disp.shape[1], a_disp.shape[0]]})
        print(f"  {pid:<10} gt {int((gt > 0).mean() * 1000) / 10:5.1f} %  "
              f"yolo inst {result.metrics.get('before_instance_count')}", flush=True)
    (OUT / f"manifest_fold{fold}.json").write_text(json.dumps(records, indent=1), encoding="utf-8")


def prepare(args) -> None:
    if args.gt_only:
        rebuild_gt()
        return
    for fold in range(5):
        if (OUT / f"manifest_fold{fold}.json").exists() and not args.force:
            print(f"fold {fold}: hotový")
            continue
        subprocess.run([sys.executable, __file__, "_fold", str(fold)], check=True)
    records = []
    for fold in range(5):
        records += json.loads((OUT / f"manifest_fold{fold}.json").read_text(encoding="utf-8"))
    (OUT / "manifest.json").write_text(json.dumps(sorted(records, key=lambda r: r["id"]), indent=1),
                                       encoding="utf-8")
    print(f"manifest: {len(records)} párov → {OUT / 'manifest.json'}")


# ---------------------------------------------------------------- query (PERUN)

def parse_boxes(text: str, size: tuple[int, int], coords: str) -> list[dict] | None:
    from tools.agent_judge.runner import parse_json
    data = parse_json(text)
    if not (isinstance(data, dict) and ("litter" in data or "objects" in data)):
        # holý zoznam [{"bbox_2d": …}, …] — parse_json by z neho vytiahol len prvý objekt
        data = None
        match = re.search(r"\[.*\]", text, re.S)
        try:
            data = {"litter": json.loads(match.group(0))} if match else None
        except json.JSONDecodeError:
            data = None
    if data is None and text.strip() in ("{}", ""):
        data = {"litter": []}
    if data is None:
        # zacyklenie: model opakuje ten istý rámik, kým nedôjde limit 2048 tokenov — JSON je
        # useknutý, ale celé "bbox_2d" pred koncom sú platné; vezmú sa bez duplikátov
        found = re.findall(r'"bbox_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', text)
        if not found:
            return None
        data = {"litter": [{"bbox_2d": [float(v) for v in f]} for f in dict.fromkeys(found)]}
    items = data.get("litter", data.get("objects", [])) if isinstance(data, dict) else data
    w, h = size
    if coords == "rel1000":
        sx, sy = w / 1000, h / 1000
    else:  # abs28: pixely obrázka zmenšeného na násobky 28
        sx = w / max(28, round(w / 28) * 28)
        sy = h / max(28, round(h / 28) * 28)
    boxes = []
    for item in items if isinstance(items, list) else []:
        box = item.get("bbox_2d") if isinstance(item, dict) else item
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            continue
        x0, y0, x1, y1 = box
        x0, x1 = sorted((max(0, min(w, x0 * sx)), max(0, min(w, x1 * sx))))
        y0, y1 = sorted((max(0, min(h, y0 * sy)), max(0, min(h, y1 * sy))))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            boxes.append({"box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                          "label": str(item.get("label", "")) if isinstance(item, dict) else ""})
    return boxes


def query(args) -> None:
    from tools.agent_judge.backends import make_backend
    backend = make_backend(args.model)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.split("@")[0])
    out = OUT / "runs" / f"{slug}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["side"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    todo = [(r, side) for r in manifest for side in ("before", "after") if (r["id"], side) not in done]
    print(f"grounding {slug}: hotových {len(done)}, na výpočet {len(todo)}", flush=True)

    def one(rec, side):
        started = time.perf_counter()
        image = OUT / "images" / f"{rec['name']}_{side}.jpg"
        reply = backend.chat("", [{"role": "user", "parts": [("PHOTO", image), PROMPT]}])
        boxes = parse_boxes(reply.text, tuple(rec[f"size_{side}"]), args.coords)
        return {"id": rec["id"], "side": side, "model": args.model.split("@")[0], "coords": args.coords,
                "boxes": boxes, "parsed": boxes is not None, "raw": reply.text,
                "seconds": round(time.perf_counter() - started, 2)}

    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, r, s): (r["id"], s) for r, s in todo}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                rec = future.result()
            except Exception as exc:
                errors += 1
                print(f"  [{n}/{len(todo)}] {futures[future]}: CHYBA {exc}", flush=True)
                if errors >= 3:
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit(3)
                continue
            errors = 0
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  [{n}/{len(todo)}] {rec['id']:<10} {rec['side']:<6} "
                  f"boxes {len(rec['boxes']) if rec['parsed'] else 'NEČITATEĽNÉ'} {rec['seconds']}s", flush=True)


# ---------------------------------------------------------------- eval (lokálne)

def components(mask, diag_frac: float = 0.01, min_frac: float = 0.0005) -> list[list[int]]:
    import cv2
    import numpy as np
    h, w = mask.shape
    k = max(1, int(round(diag_frac * (h * h + w * w) ** 0.5)))
    merged = cv2.dilate((mask > 0).astype(np.uint8), np.ones((k, k), np.uint8))
    n, labels = cv2.connectedComponents(merged)
    boxes = []
    for i in range(1, n):
        ys, xs = np.nonzero((labels == i) & (mask > 0))
        if len(xs) >= min_frac * h * w:
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return boxes


def box_mask(boxes, shape):
    import numpy as np
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
    return m


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(pred, gt, thr: float) -> int:
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for iou, i, j in pairs:
        if iou < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i), used_g.add(j)
            tp += 1
    return tp


def score_image(pred, gt_mask) -> dict:
    import numpy as np
    gt = gt_mask > 0
    gt_boxes = components(gt_mask)
    pm, gm = box_mask(pred, gt.shape), box_mask(gt_boxes, gt.shape)
    union = (pm | gm).sum()
    hits = 0
    for x0, y0, x1, y1 in pred:
        cell = gt[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
        hits += bool(cell.size and cell.mean() >= 0.05)
    rec = {"n_pred": len(pred), "n_gt": len(gt_boxes),
           "region_iou": float((pm & gm).sum() / union) if union else 1.0,
           "pixel_recall": float((gt & pm).sum() / gt.sum()) if gt.sum() else None,
           "hits": hits}
    for thr in (0.3, 0.5):
        rec[f"tp{thr}"] = match(pred, gt_boxes, thr)
    return rec


def summarize(rows: list[dict]) -> dict:
    import numpy as np
    n_pred = sum(r["n_pred"] for r in rows)
    n_gt = sum(r["n_gt"] for r in rows)
    out = {"images": len(rows), "boxes": n_pred, "gt_components": n_gt,
           "region_iou": float(np.mean([r["region_iou"] for r in rows])),
           "pixel_recall": float(np.mean([r["pixel_recall"] for r in rows if r["pixel_recall"] is not None])),
           "hit_precision": sum(r["hits"] for r in rows) / n_pred if n_pred else None,
           "empty": sum(r["n_pred"] == 0 for r in rows)}
    for thr in (0.3, 0.5):
        tp = sum(r[f"tp{thr}"] for r in rows)
        p, r_ = (tp / n_pred if n_pred else 0.0), (tp / n_gt if n_gt else 0.0)
        out[f"f1@{thr}"] = 2 * p * r_ / (p + r_) if p + r_ else 0.0
        out[f"precision@{thr}"], out[f"recall@{thr}"] = p, r_
    return out


def evaluate(args) -> None:
    import cv2
    import numpy as np
    from scipy.stats import wilcoxon
    manifest = {r["id"]: r for r in json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))}
    methods: dict[str, dict] = {}
    yolo_before, yolo_after, yolo_mask_iou = {}, {}, {}
    for pid, rec in manifest.items():
        gt = cv2.imread(str(OUT / "gt" / f"{rec['name']}.png"), cv2.IMREAD_GRAYSCALE)
        ym = cv2.imread(str(OUT / "yolo" / f"{rec['name']}_before.png"), cv2.IMREAD_GRAYSCALE)
        ya = cv2.imread(str(OUT / "yolo" / f"{rec['name']}_after.png"), cv2.IMREAD_GRAYSCALE)
        yolo_before[pid] = components(ym)
        yolo_after[pid] = components(ya)
        inter, union = ((gt > 0) & (ym > 0)).sum(), ((gt > 0) | (ym > 0)).sum()
        yolo_mask_iou[pid] = float(inter / union) if union else 1.0
    methods["yolo26_cv"] = {"before": yolo_before, "after": yolo_after}
    for path in sorted((OUT / "runs").glob("*.jsonl")):
        recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        entry = {"before": {}, "after": {}, "unparsed": 0, "seconds": []}
        for r in recs:
            # znova z raw: parse_boxes medzičasom vie useknuté zacyklené odpovede
            size = tuple(manifest[r["id"]][f"size_{r['side']}"])
            boxes = parse_boxes(r["raw"], size, r["coords"])
            entry[r["side"]][r["id"]] = [b["box"] for b in boxes or []]
            entry["unparsed"] += boxes is None
            entry["looped"] = entry.get("looped", 0) + (not r["parsed"] and boxes is not None)
            entry["seconds"].append(r["seconds"])
        methods[path.stem] = entry

    report, per_pair = {"yolo_mask_iou": float(np.mean(list(yolo_mask_iou.values())))}, {}
    ids = sorted(manifest)
    for name, entry in methods.items():
        if set(ids) - set(entry["before"]):
            print(f"{name}: chýba {len(set(ids) - set(entry['before']))} fotografií „pred“, preskočené")
            continue
        rows = {}
        for pid in ids:
            gt = cv2.imread(str(OUT / "gt" / f"{manifest[pid]['name']}.png"), cv2.IMREAD_GRAYSCALE)
            rows[pid] = score_image(entry["before"][pid], gt)
        per_pair[name] = rows
        summary = summarize(list(rows.values()))
        after = [len(entry["after"].get(pid, [])) for pid in ids if pid in entry["after"]]
        summary["after_boxes_mean"] = float(np.mean(after)) if after else None
        summary["after_empty"] = sum(a == 0 for a in after)
        if "unparsed" in entry:
            summary["unparsed"] = entry["unparsed"]
            summary["looped_truncated"] = entry.get("looped", 0)
            summary["seconds_median"] = float(np.median(entry["seconds"]))
        report[name] = summary

    base = per_pair.get("yolo26_cv")
    rng = random.Random(0)
    for name, rows in per_pair.items():
        if name == "yolo26_cv" or base is None:
            continue
        diff = np.array([rows[p]["region_iou"] - base[p]["region_iou"] for p in ids])
        boots = [float(np.mean([diff[rng.randrange(len(diff))] for _ in diff])) for _ in range(5000)]
        report[name]["vs_yolo_region_iou"] = {
            "diff": float(diff.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0,
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}
    (OUT / "grounding_eval.json").write_text(json.dumps({"summary": report, "per_pair": per_pair},
                                                       indent=1, default=float), encoding="utf-8")
    print(json.dumps(report, indent=1, default=float))
    if args.render:
        render(manifest, methods, ids)


def render(manifest, methods, ids) -> None:
    """Náhľady: ručná maska (zelená), YOLO (modrá), Qwen (červená) na fotografii „pred“."""
    import cv2
    out = OUT / "preview"
    out.mkdir(exist_ok=True)
    colors = {"yolo26_cv": (255, 128, 0)}
    for pid in ids:
        rec = manifest[pid]
        img = cv2.imread(str(OUT / "images" / f"{rec['name']}_before.jpg"))
        gt = cv2.imread(str(OUT / "gt" / f"{rec['name']}.png"), cv2.IMREAD_GRAYSCALE)
        img[gt > 0] = (0.5 * img[gt > 0] + [0, 110, 0]).astype("uint8")
        for name, entry in methods.items():
            color = colors.get(name, (0, 0, 255) if "32b" in name else (0, 200, 255))
            for x0, y0, x1, y1 in entry["before"].get(pid, []):
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, 3)
        cv2.imwrite(str(out / f"{rec['name']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"náhľady → {out}")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "_fold":
        prepare_fold(int(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--force", action="store_true")
    p.add_argument("--gt-only", action="store_true", help="len prepísať ručné masky gt/ podľa manifestu")
    q = sub.add_parser("query")
    q.add_argument("--model", required=True)
    q.add_argument("--coords", choices=("rel1000", "abs28"), required=True)
    q.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("eval")
    e.add_argument("--render", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "query": query, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
