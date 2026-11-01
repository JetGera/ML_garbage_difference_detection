"""Quantitative check of the CLIP relevance gate (the first-line off-topic filter).

Until now the gate had only a three-image smoke test; experiments.md left this as
an open TODO "for chapter 3". This measures it in the exact production
configuration (the gate's defaults are what api/.env ships).

Populations, reported separately because they fail for different reasons:
  before    — real litter scenes: must pass;
  after     — the same places after cleaning: must ALSO pass, otherwise a
              successful cleanup is rejected as off-topic;
  negatives — renders, screenshots and other unrelated images: must be rejected;
  borderline_indoor — a real clean-up photographed indoors: reported, not scored.

The negative set is small (14 images after the eye-check relabelling below), so
counts are printed next to every rate; a percentage over 14 items must not be read
as more precise than it is.

    python tools/eval_relevance.py [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "metrics"))

from launcher.relevance import RelevanceGate  # noqa: E402
from extract_method_metrics import discover_pairs  # noqa: E402

TESTS = _PROJEKT.parent / "Dataset" / "!tests"
RANDOM = TESTS / "FAKE_CLEANUP" / "Random photos"
# Labels were checked by eye, not taken from folder names (24.09.2026):
#   Random photos/7 is a real landfill photo and its flat-colour paint-over, i.e. a
#     tampering test. It is relevant on purpose; catching it is the anti-tamper
#     veto's job, so it must not be scored as a relevance-gate negative.
#   INDOORS is a garage full of junk bags and the same garage emptied: a genuine
#     clean-up, only indoors. Borderline for this app, reported on its own.
TAMPER_DIRS = {RANDOM / "7"}
NEGATIVE_DIRS = [RANDOM]
BORDERLINE_DIRS = [TESTS / "INDOORS"]
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
OUT = _PROJEKT / "results" / "eval_relevance" / "relevance_gate.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu",
                        help="cpu by default so it can run next to a GPU job")
    args = parser.parse_args()

    gate = RelevanceGate(device=args.device)  # production defaults
    pairs = discover_pairs()[0]
    populations = {
        "before": [(p["pair_id"], Path(p["before_path"])) for p in pairs],
        "after": [(p["pair_id"], Path(p["after_path"])) for p in pairs],
        "negatives": sorted(
            (f"{d.name}/{f.relative_to(d)}", f)
            for d in NEGATIVE_DIRS for f in d.rglob("*")
            if f.suffix.lower() in IMAGE_EXT and f.parent not in TAMPER_DIRS
        ),
        "borderline_indoor": sorted(
            (f"{d.name}/{f.relative_to(d)}", f)
            for d in BORDERLINE_DIRS for f in d.rglob("*") if f.suffix.lower() in IMAGE_EXT
        ),
    }

    report = {"config": {"model": gate.model_name, "pretrained": gate.pretrained,
                         "min_relevant_prob": gate.min_relevant_prob,
                         "uncertain_margin": gate.uncertain_margin,
                         "on_uncertain": gate.on_uncertain}}
    for name, items in populations.items():
        rows = []
        for item_id, path in items:
            r = gate.check(path, side="pred" if name == "before" else "po")
            rows.append({"id": item_id, "relevant": r.relevant, "available": r.available,
                         "confidence": round(r.confidence, 4), "uncertain": r.uncertain,
                         "top_label": r.top_label})
        ran = [x for x in rows if x["available"]]
        accepted = sum(1 for x in ran if x["relevant"])
        uncertain = sum(1 for x in ran if x["uncertain"])
        # Borderline images have no right answer; they are reported, not scored.
        want_accept = name not in ("negatives", "borderline_indoor")
        correct = accepted if want_accept else len(ran) - accepted
        report[name] = {"n": len(rows), "ran": len(ran), "accepted": accepted,
                        "correct": correct, "uncertain": uncertain, "rows": rows}
        verb = "prijaté" if want_accept else "odmietnuté"
        print(f"{name:<10} {verb}: {correct}/{len(ran)} ({100 * correct / max(len(ran), 1):.1f} %)"
              f"   neisté: {uncertain}")
        tag = "prijaté" if name == "borderline_indoor" else "chyba"
        shown = [x for x in ran if x["relevant"]] if name == "borderline_indoor"             else [x for x in ran if x["relevant"] != want_accept]
        for x in shown:
            print(f"    {tag}: {x['id']:<40} conf={x['confidence']:.3f} top={x['top_label']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
