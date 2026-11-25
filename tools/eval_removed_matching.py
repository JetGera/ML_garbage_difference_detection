"""Experiment: počet odstránených kusov zo zhody masiek namiesto rozdielu počtov (02.11.2026).

Body za množstvo dnes rátajú odstránené kusy ako max(0, n_pred − n_po). Rozdiel počtov
nevie, KTORÉ kusy zmizli: keď detektor na „po“ nájde niečo nové (tieň, list), odstránený
kus sa „vyruší“, a kus, ktorý z fotografie „po“ vypadol len preto, že je mimo záberu, sa
zráta ako odstránený.

Tu sa každý kus z fotografie „pred“ (vlastná farba v before_masks.png) posúdi zvlášť:
masky z „po“ sa premietnu homografiou LoFTR do súradníc „pred“ (ako náhľad výsledku,
launcher/result_preview.py) a kus je

  mimo záberu   ak menej ako polovica kusu leží v zábere fotografie „po“,
  zostal        ak ho rozšírená maska „po“ pokrýva aspoň na COVER (predvolene 30 %),
  odstránený    inak.

Bez zarovnania sa použije rozdiel počtov. Porovnanie po druhoch dvojíc
z results/freeze/verdict/signals_p16full0.json:

  cleaned        očakávané ≈ všetky kusy odstránené
  still_garbage  ≈ 0, self (tá istá fotografia) presne 0
  framed_out     odpad vystrihnutý zo záberu sa nesmie rátať ako odstránený
  partial        medzi

    python tools/eval_removed_matching.py --out results/removed_matching/p16.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from api.litter_types import _instances  # noqa: E402
from api.server import get_runner, get_scene_matcher  # noqa: E402
from launcher.result_preview import _after_to_preview  # noqa: E402

DATASET = _PROJEKT.parent / "Dataset"
SIGNALS = _PROJEKT / "results" / "freeze" / "verdict" / "signals_p16full0.json"
FAKES = _PROJEKT / "results" / "eval_hybrid" / "fakes_current"


def local(path: str) -> Path:
    if "/dp/Dataset/" in path:
        return DATASET / path.split("/dp/Dataset/", 1)[1]
    return FAKES / Path(path).name


def match_pieces(matcher, before, after, before_masks, after_masks, cover: float, grow: int) -> dict | None:
    canvas = cv2.imread(str(before_masks), cv2.IMREAD_COLOR)
    image = cv2.imread(str(before), cv2.IMREAD_COLOR)
    raw_after = cv2.imread(str(after_masks), cv2.IMREAD_GRAYSCALE)
    if canvas is None or image is None or raw_after is None:
        return None
    h, w = image.shape[:2]
    if canvas.shape[:2] != (h, w):
        canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_NEAREST)
    after_full = (raw_after[..., 0] if raw_after.ndim == 3 else raw_after) > 0
    remaining = _after_to_preview(matcher, before, after, after_full, (h, w))
    aligned = matcher.align_pair(before, after)
    if remaining is None or aligned is None:
        return None
    in_frame = cv2.resize((aligned["overlap_mask"] > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    k = max(3, int(round(grow * max(h, w) / 1280)) | 1)
    grown = cv2.dilate(remaining.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    removed, stayed, outside = 0, 0, 0
    for piece in _instances(canvas):
        area = int(piece.sum())
        visible = piece & in_frame
        if int(visible.sum()) < 0.5 * area:
            outside += 1
        elif int((visible & grown).sum()) >= cover * int(visible.sum()):
            stayed += 1
        else:
            removed += 1
    return {"removed": removed, "stayed": stayed, "outside": outside}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=_PROJEKT / "results" / "removed_matching" / "p16.json")
    parser.add_argument("--cover", type=float, default=0.3)
    parser.add_argument("--grow", type=int, default=9, help="rozšírenie masky „po“ v px pri dlhšej strane 1280")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = json.loads(SIGNALS.read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    matcher = get_scene_matcher()  # najprv: zdieľané modely zaregistruje pre runner
    runner = get_runner()
    out = []
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        before, after = local(row["before"]), local(row["after"])
        rec = {"id": row["id"], "kind": row["kind"]}
        try:
            result = runner.analyze(before, after)
            nb = int(result.metrics.get("before_instance_count", 0))
            na = int(result.metrics.get("after_instance_count", 0))
            art = result.artifacts or {}
            rec.update(n_before=nb, n_after=na, count_removed=max(0, nb - na))
            m = match_pieces(matcher, before, after, art.get("before_masks"), art.get("after_masks"),
                             args.cover, args.grow) if art.get("before_masks") and art.get("after_masks") else None
            rec["match"] = m
        except Exception as exc:  # noqa: BLE001 — jedna zlá dvojica nezastaví experiment
            rec["error"] = str(exc)
        out.append(rec)
        print(f"[{i}/{len(rows)}] {rec['id']} {rec['kind']}: {rec.get('n_before')}→{rec.get('n_after')} "
              f"rozdiel {rec.get('count_removed')} zhoda {rec.get('match')} ({time.time() - t0:.0f} s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    by_kind = defaultdict(list)
    for r in out:
        if r.get("n_before"):
            by_kind[r["kind"]].append(r)
    print(f"\n{'druh':<18}{'n':>4}  {'rozdiel/pred':>13}  {'zhoda/pred':>11}  {'mimo záberu':>12}  bez zarovnania")
    for kind, items in sorted(by_kind.items()):
        diff = statistics.mean(r["count_removed"] / r["n_before"] for r in items)
        matched = [r for r in items if r["match"]]
        frac = statistics.mean(r["match"]["removed"] / r["n_before"] for r in matched) if matched else float("nan")
        outside = statistics.mean(r["match"]["outside"] / r["n_before"] for r in matched) if matched else float("nan")
        print(f"{kind:<18}{len(items):>4}  {diff:>13.2f}  {frac:>11.2f}  {outside:>12.2f}  {len(items) - len(matched)}")
    print(f"výsledky: {args.out}")


if __name__ == "__main__":
    main()
