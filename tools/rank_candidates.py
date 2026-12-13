"""Výber kandidátov podľa DVOCH metrík naraz: zhoda masiek a kvalita verdiktu.

Prečo: 8. septembra 2026 sa ukázalo, že metriky sa rozchádzajú — váhy s IoU 0.5101 (+25 %)
dali vyváženú presnosť hybridu 0.733 oproti 0.772 u predchádzajúcich. Výber iba
podľa IoU vedie zle, výber iba podľa verdiktu je slepý ku kvalite masiek.

Skript zbiera obe metriky zo všetkých behov a stavia Paretov front: kandidáti,
ktorých nikto neprekonáva súčasne v oboch osiach.

    python tools/rank_candidates.py --results-root /mnt/project/.../results
    python tools/rank_candidates.py --results-root ... --hybrid-logs ~/dp/jobs
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read_iou(results_root: Path) -> dict[str, dict]:
    """Zbiera IoU zo všetkých adresárov eval_*/latest/metrics.json."""
    out: dict[str, dict] = {}
    for d in sorted(results_root.glob("eval_*")):
        mj = d / "latest" / "metrics.json"
        if not mj.exists():
            cand = sorted(d.glob("*/metrics.json"))
            if not cand:
                continue
            mj = cand[-1]
        try:
            data = json.loads(mj.read_text(encoding="utf-8"))
        except Exception:
            continue
        methods = data.get("methods") or []
        if not methods:
            continue
        entries = methods[0].get("entries") or []
        ious = [e["pixel_metrics"]["iou"] for e in entries
                if e.get("pixel_metrics") and e["pixel_metrics"].get("iou") is not None]
        if not ious:
            continue
        tag = d.name[len("eval_"):]
        # Rozptyl po foldoch je dôležitejší než priemer: pri 52 pároch dosahuje std medzi foldmi 0.13,
        # a kandidáti líšiaci sa o 0.05 sú štatisticky nerozlíšiteľní.
        agg = (methods[0].get("aggregates") or {}).get("iou_across_folds") or {}
        out[tag] = {
            "iou": sum(ious) / len(ious),
            "n": len(ious),
            "zeros": sum(1 for v in ious if v == 0),
            "latency": _median([e.get("latency_ms") for e in entries if e.get("latency_ms")]),
            "fold_mean": agg.get("mean"),
            "fold_std": agg.get("std"),
        }
    return out


def _median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else (vals[m - 1] + vals[m]) / 2


def read_hybrid(logs_dir: Path) -> dict[str, dict]:
    """Vyberá vyváženú presnosť z logov hybrid_check_*.out."""
    out: dict[str, dict] = {}
    for f in sorted(logs_dir.glob("hybrid_check_*.out")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        mw = re.search(r"YOLO:\s+\S*/([^/\s]+\.pt)", text)
        mb = re.search(r"full hybrid \(shipped\)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
        if not (mw and mb):
            continue
        out[mw.group(1)] = {
            "recall": float(mb.group(1)),
            "spec": float(mb.group(2)),
            "balanced": float(mb.group(3)),
            "log": f.name,
        }
    return out


def pareto(rows: list[dict], keys: tuple[str, str], eps: float = 0.01) -> list[dict]:
    """Kandidáti, ktorých nikto neprekonáva v oboch osiach VÝRAZNE.

    Tolerancia je povinná. Bez nej p4_mix_s0 vypadával z frontu kvôli prehre
    o 0.001 vyváženej presnosti — pritom dva behy tej istej
    konfigurácie, líšiace sa iba seedom, sa rozchádzajú o 0.05-0.08 v IoU.
    Dominancia v rámci šumu merania nie je dominancia, ale ilúzia presnosti.

    Predvolená hodnota 0.01 je zvolená s rezervou nadol: je o rád
    menšia než pozorovaný rozptyl medzi seedmi, preto zahadzuje iba zjavné
    zhody, a nie reálne rozdiely.
    """
    front = []
    for a in rows:
        dominated = any(
            b is not a
            and b[keys[0]] >= a[keys[0]] - eps and b[keys[1]] >= a[keys[1]] - eps
            and (b[keys[0]] > a[keys[0]] + eps or b[keys[1]] > a[keys[1]] + eps)
            for b in rows
        )
        if not dominated:
            front.append(a)
    return front



def print_markdown(rows: list[dict], front: set[int]) -> None:
    """Výsledná tabuľka v markdown — pre kapitolu o výsledkoch."""
    print()
    print("| kandidát | IoU | vyváž. presnosť | ms/pár | Paretov front |")
    print("|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: -x["iou"]):
        print("| `%s` | %.4f | %.3f | %s | %s |" % (
            r["name"], r["iou"], r["balanced"],
            "%.0f" % r["latency"] if r["latency"] else "—",
            "**áno**" if id(r) in front else ""))
    print()
    print("Paretov front — kandidáti, ktorých nikto neprekonáva v oboch osiach naraz.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--hybrid-logs", type=Path, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--epsilon", type=float, default=0.01,
                    help="tolerancia Paretovho frontu: rozdiel menší než ona sa považuje za šum")
    ap.add_argument("--markdown", action="store_true",
                    help="výsledná tabuľka v markdown — vkladá sa do práce tak, ako je")
    ap.add_argument("--only", default=None,
                    help="podreťazec v názve behu, napr. v55 — aby sa nemiešali "
                         "merania z rôznych verzií kódu")
    args = ap.parse_args()

    ious = read_iou(args.results_root)
    # Čísla získané rôznymi verziami kódu sa v jednej tabuľke miešať nesmú:
    # do 17.09.2026 sa hodnotilo po 52 pároch z 55 a s maskami v zníženom rozlíšení.
    if args.only:
        ious = {k: v for k, v in ious.items() if args.only in k}
    hyb = read_hybrid(args.hybrid_logs) if args.hybrid_logs else {}

    print("=== METRIKA 1: zhoda masiek (eval_cv) ===")
    print("%-26s %8s %16s %6s %7s %8s" % (
        "beh", "IoU", "po foldoch ±std", "núl", "n", "ms/pár"))
    print("-" * 76)
    for tag, v in sorted(ious.items(), key=lambda kv: -kv[1]["iou"])[: args.top]:
        fold = ("%.4f ±%.4f" % (v["fold_mean"], v["fold_std"])
                if v.get("fold_mean") is not None else "—")
        print("%-26s %8.4f %16s %6d %7d %8s" % (
            tag[:25], v["iou"], fold, v["zeros"], v["n"],
            "%.0f" % v["latency"] if v["latency"] else "—"))
    print()
    print("std po foldoch ukazuje, či sú kandidáti rozlíšiteľní: rozdiel menší než std — šum.")

    if hyb:
        print()
        print("=== METRIKA 2: kvalita verdiktu (hybrid) ===")
        print("%-30s %8s %8s %10s" % ("váhy", "recall", "špecif.", "vyváž."))
        print("-" * 60)
        for w, v in sorted(hyb.items(), key=lambda kv: -kv[1]["balanced"]):
            print("%-30s %8.3f %8.3f %10.3f" % (w[:29], v["recall"], v["spec"], v["balanced"]))

    # Priraďovanie názvov: tagy hodnotení obrastajú prefixmi behov (fx_, control_, p1_),
    # a váhy sa volajú <názov>_best.pt. Zjednocujeme podľa spoločného jadra názvu.
    def core(name: str) -> str:
        n = name.replace(".pt", "")
        for pref in ("fx_", "fixed_", "eval_"):
            if n.startswith(pref):
                n = n[len(pref):]
        # _v55 — značka prepočtu na opravenom kóde (55 párov namiesto 52); k váham
        #        sa nevzťahuje, preto sa pri zjednocovaní názvov odstraňuje.
        for suf in ("_best", "_fixed", "_pinned", "_v55"):
            if n.endswith(suf):
                n = n[: -len(suf)]
        return n

    hyb_by_core = {core(w): (w, v) for w, v in hyb.items()}
    rows = []
    seen: set[str] = set()
    for tag, v in sorted(ious.items(), key=lambda kv: -kv[1]["iou"]):
        c = core(tag)
        hit = hyb_by_core.get(c)
        if hit is None:
            continue
        if c in seen:      # tie isté váhy boli vyhodnotené viackrát — berieme najlepší beh
            continue
        seen.add(c)
        rows.append({"name": tag, "weights": hit[0], "iou": v["iou"],
                     "balanced": hit[1]["balanced"], "zeros": v["zeros"], "latency": v["latency"]})

    if rows:
        print()
        print("=== OBE METRIKY NARAZ ===")
        print("%-28s %8s %10s %8s  %s" % ("kandidát", "IoU", "vyváž.", "ms/pár", "Paretov front"))
        print("-" * 72)
        front = {id(r) for r in pareto(rows, ("iou", "balanced"), args.epsilon)}
        for r in sorted(rows, key=lambda x: -(x["iou"] + x["balanced"])):
            print("%-28s %8.4f %10.3f %8s  %s" % (
                r["name"][:27], r["iou"], r["balanced"],
                "%.0f" % r["latency"] if r["latency"] else "—",
                "ÁNO" if id(r) in front else ""))
        print()
        print("Paretov front — kandidáti, ktorých nikto neprekonáva v oboch osiach naraz.")
        print("Tolerancia %.3f: rozdiel menší než ona — šum, nie prevaha." % args.epsilon)
        print("Výber vnútri frontu — rozhodnutie o tom, čo je dôležitejšie: masky alebo verdikt.")
        if args.markdown:
            print_markdown(rows, front)
    else:
        print()
        print("Párov «IoU + verdikt» zatiaľ nie je: hybrid sa nepočítal pre tie váhy, ktoré vyhodnotil eval_cv.")


if __name__ == "__main__":
    main()
