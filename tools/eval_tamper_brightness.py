"""Copy-move veto and brightness matching of `after` — measurement on the local GPU.

Both are behind FUSION_CONFIG flags that are off by default; this script decides
whether turning them on is worth it. Every item goes through the production hybrid
runner (`create_runner("hybrid")`), the raw signals are stored, and the thresholds
are swept offline with `fuse()`.

Runs:
  base      flags off, copy-move signal computed but never vetoing (threshold 10**9);
            123-pair population + 6 generated afters + 60 attack pairs
            (datasets/attacks, levels flat/blur/patch)
  lab_mean  detector gets `after` with the L channel mean/std of `before`; population + generated
  lab_hist  the same with full L-histogram matching

    python tools/eval_tamper_brightness.py            # extraction (incremental) + report
    python tools/eval_tamper_brightness.py --report   # report only
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

_PROJEKT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJEKT))
sys.path.insert(0, str(_PROJEKT / "launcher"))
sys.path.insert(0, str(_PROJEKT / "tools"))

from hybrid_population import NEG_KINDS, photo_population  # noqa: E402

OUT = _PROJEKT / "results" / "tamper" / "eval_tamper_brightness.json"
SIGNALS = _PROJEKT / "results" / "signals_r2" / "signals_p16full0_r2.json"
ATTACKS = _PROJEKT / "datasets" / "attacks"
CLUSTER = {"/mnt/home/mastke283/dp/Dataset": str(_PROJEKT.parent / "Dataset"),
           "/mnt/home/mastke283/dp/projekt": str(_PROJEKT)}


def _local(path: str) -> str:
    for src, dst in CLUSTER.items():
        path = path.replace(src, dst)
    return str(Path(path))


def items() -> tuple[list[dict], list[dict]]:
    records = json.loads(SIGNALS.read_text(encoding="utf-8"))
    kept, generated, _ = photo_population(records)
    kept = [r for r in kept if r["kind"] == "cleaned" or r["kind"] in NEG_KINDS]
    population = [{"id": r["id"], "kind": r["kind"], "label": r["label"],
                   "before": _local(r["before"]), "after": _local(r["after"])} for r in kept]
    population += [{"id": r["id"], "kind": "generated", "label": 0,
                    "before": _local(r["before"]), "after": _local(r["after"])} for r in generated]
    attacks = []
    for scene in sorted(p for p in ATTACKS.iterdir() if p.is_dir()):
        for level in ("flat", "blur", "patch"):
            attacks.append({"id": f"{scene.name}_{level}", "kind": f"attack_{level}", "label": 0,
                            "before": str(scene / "before.jpg"), "after": str(scene / f"after_{level}.jpg")})
    return population, attacks


def extract() -> None:
    from launcher.hybrid_fusion import FUSION_CONFIG
    from launcher.runners import create_runner

    done = {}
    if OUT.exists():
        for r in json.loads(OUT.read_text(encoding="utf-8")):
            done[(r["run"], r["id"])] = r
    population, attacks = items()
    plan = [("base", it) for it in population + attacks]
    plan += [(mode, it) for mode in ("lab_mean", "lab_hist") for it in population]

    runner = create_runner("hybrid")
    records = list(done.values())
    for k, (run, it) in enumerate(plan, 1):
        if (run, it["id"]) in done:
            continue
        FUSION_CONFIG["copymove_veto_min_group"] = 10**9 if run == "base" else None
        FUSION_CONFIG["after_brightness_match"] = None if run == "base" else run
        t0 = time.time()
        rec = {"run": run, **it}
        try:
            res = runner.analyze(it["before"], it["after"])
            rec.update(score=float(res.metrics["cleanup_score"]), verdict=res.metrics["hybrid_verdict"],
                       signals=runner.last_signals, seconds=round(time.time() - t0, 1))
            # Artefakty detektora (masky v plnom rozlíšení) tu netreba, zaberajú miesto.
            shutil.rmtree(Path(res.preview_image_path).parent, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{k}/{len(plan)}] {run} {it['id']} -> {rec.get('verdict', rec.get('error'))} "
              f"s={rec.get('score', float('nan')):.3f} cm={(rec.get('signals') or {}).get('copymove_group')}",
              flush=True)


def _balanced(rows: list[dict]) -> tuple[float, int, int, int, int]:
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    tp = sum(r["verdict"] == "cleaned" for r in pos)
    fp = sum(r["verdict"] == "cleaned" for r in neg)
    return 0.5 * (tp / len(pos) + (1 - fp / len(neg))), tp, len(pos), fp, len(neg)


def report() -> dict:
    from launcher.hybrid_fusion import fuse

    data = [r for r in json.loads(OUT.read_text(encoding="utf-8")) if "error" not in r]
    errors = [r for r in json.loads(OUT.read_text(encoding="utf-8")) if "error" in r]
    out: dict = {"errors": [(r["run"], r["id"], r["error"]) for r in errors]}

    base = [r for r in data if r["run"] == "base"]
    pop = [r for r in base if r["kind"] not in ("generated",) and not r["kind"].startswith("attack_")]

    # --- copy-move sweep ---
    sweep = []
    for thr in (None, 3, 4, 5, 6, 8, 10, 15):
        cfg = {"copymove_veto_min_group": thr}
        refused = {r["id"]: fuse(r["signals"], cfg).verdict for r in base}
        rows = [{**r, "verdict": refused[r["id"]]} for r in pop]
        bal, tp, npos, fp, nneg = _balanced(rows)
        entry = {"threshold": thr, "balanced": round(bal, 4), "tp": f"{tp}/{npos}", "fp": f"{fp}/{nneg}"}
        for kind in ("generated", "attack_flat", "attack_blur", "attack_patch"):
            sub = [r for r in base if r["kind"] == kind]
            entry[kind + "_passed"] = f"{sum(refused[r['id']] == 'cleaned' for r in sub)}/{len(sub)}"
        sweep.append(entry)
    out["copymove_sweep"] = sweep
    out["copymove_honest_cleaned"] = sorted(
        [(r["id"], r["signals"].get("copymove_group")) for r in pop if r["label"] == 1
         and (r["signals"].get("copymove_group") or 0) >= 3], key=lambda x: -x[1])
    out["copymove_attacks"] = {r["id"]: [r["verdict"], r["signals"].get("copymove_group")]
                               for r in base if r["kind"].startswith("attack_") or r["kind"] == "generated"}

    # --- brightness ---
    by_run = {}
    for run in ("base", "lab_mean", "lab_hist"):
        rows = [r for r in data if r["run"] == run and r["kind"] != "generated"
                and not r["kind"].startswith("attack_")]
        if not rows:
            continue
        bal, tp, npos, fp, nneg = _balanced(rows)
        by_run[run] = {"n": len(rows), "balanced": round(bal, 4), "tp": f"{tp}/{npos}", "fp": f"{fp}/{nneg}",
                       "false_cleaned": sorted(r["id"] for r in rows if r["label"] == 0 and r["verdict"] == "cleaned"),
                       "missed": sorted(r["id"] for r in rows if r["label"] == 1 and r["verdict"] != "cleaned")}
        gen = [r for r in data if r["run"] == run and r["kind"] == "generated"]
        by_run[run]["generated_passed"] = f"{sum(r['verdict'] == 'cleaned' for r in gen)}/{len(gen)}"
    out["brightness"] = by_run
    if "base" in by_run:
        base_v = {r["id"]: r["verdict"] for r in base}
        for run in ("lab_mean", "lab_hist"):
            changed = [(r["id"], r["label"], base_v.get(r["id"]), r["verdict"]) for r in data
                       if r["run"] == run and base_v.get(r["id"]) != r["verdict"]]
            out[f"changed_{run}"] = changed

    OUT.with_name(OUT.stem + "_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not args.report:
        extract()
    report()
