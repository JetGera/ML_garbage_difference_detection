"""CLI pre P40. Spúšťa sa z koreňa `projekt`:

    # dev (fold 3), Gemini, všetky podmienky
    python -m tools.agent_judge --model gemini:gemini-2.5-flash --split dev --condition S0 S0b S1 S2 M1 M2

    # test, Qwen cez vLLM na klastri, 8 párov naraz
    python -m tools.agent_judge --model openai:Qwen/Qwen3-VL-32B-Instruct@http://localhost:8000 \\
        --split test --condition S2 --workers 8

    # leave-one-tool-out
    python -m tools.agent_judge --model ... --split test --condition S2 --drop-tools litter_visibility --tag no_fov

Výstup: results/agent/runs/<model>/<podmienka>[_<tag>].jsonl, jeden riadok na pár. Hotové
páry sa pri opakovanom spustení preskočia (pokračovanie po prerušení). Pred behom na teste
sa vypíše hash kódu — ten istý ako pri dev behoch znamená, že sa nič nemenilo.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .backends import make_backend
from .runner import CONDITIONS, code_hash, run_condition
from .split import PROJEKT, load_pairs
from .tools import BUNDLES, HIRES, TOOLS, Bundle

RUNS = PROJEKT / "results" / "agent" / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="gemini:<model> | openai:<model>@<url>")
    parser.add_argument("--condition", nargs="+", required=True, choices=CONDITIONS)
    parser.add_argument("--split", choices=("dev", "test", "all"), required=True)
    parser.add_argument("--population", nargs="+", default=["photo", "generated"])
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--expert-steps", type=int, default=4)
    parser.add_argument("--drop-tools", nargs="*", default=[], choices=sorted(TOOLS))
    parser.add_argument("--exclude-web", action="store_true",
                        help="vynechať páry, kde niektorá snímka nemá v EXIF fotoaparát (internetové)")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=0, help="max_tokens na volanie (0 = predvolené backendu)")
    parser.add_argument("--sampling", default="", help='JSON, napr. {"temperature": 1.0, "top_p": 0.95, "top_k": 20}')
    parser.add_argument("--zoom-original", action="store_true",
                        help="P40i: zoom vyrezáva z originálu, nie z 1536 px obrázka balíka")
    parser.add_argument("--tiles", type=int, default=0, help="P40i: k úvodu páru n×n dlaždíc z originálu (0 = nie)")
    parser.add_argument("--max-errors", type=int, default=3,
                        help="po toľkých chybách párov za sebou koniec s kódom 3 (spadnutý server)")
    parser.add_argument("--bundles", type=Path, default=BUNDLES,
                        help="koreň balíkov (napr. results/agent/bundles_attack_card); berú sa len páry, ktoré v ňom sú")
    args = parser.parse_args()

    backend = make_backend(args.model, json_mode=not args.no_json_mode)
    # P40f (Thinking): dlhšie odpovede a odporúčané vzorkovanie; len pre openai: backend
    if args.max_tokens:
        backend.max_tokens = args.max_tokens
    if args.sampling:
        backend.sampling = json.loads(args.sampling)
    HIRES["zoom_original"], HIRES["tiles"] = args.zoom_original, args.tiles
    pairs = [p for p in load_pairs(tuple(args.population))
             if (args.split == "all" or p["split"] == args.split) and (not args.ids or p["id"] in args.ids)]
    root = args.bundles if args.bundles.is_absolute() else PROJEKT / args.bundles
    if root != BUNDLES:  # útočné/čiastočné sady: len páry, ktoré v nich sú
        pairs = [p for p in pairs if (root / p["id"] / "bundle.json").exists()]
    missing = [p["id"] for p in pairs if not (root / p["id"] / "bundle.json").exists()]
    if missing:
        sys.exit(f"chýbajú balíky ({len(missing)}): {missing[:5]}… — najprv tools/agent_bundle.py")
    bundles = {p["id"]: Bundle(p["id"], root) for p in pairs}
    if args.exclude_web:
        bundles = {k: b for k, b in bundles.items() if all(b.data["exif_camera"].values())}
    ids = sorted(bundles)[: args.limit or None]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.split("@")[0])
    print(f"model {backend.name} | párov {len(ids)} ({args.split}) | kód {code_hash()}", flush=True)

    for condition in args.condition:
        name = condition + (f"_{args.tag}" if args.tag else "")
        out = RUNS / slug / f"{name}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if out.exists():
            done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
        todo = [i for i in ids if i not in done]
        print(f"== {name}: hotových {len(done)}, na výpočet {len(todo)} → {out}", flush=True)
        lock = threading.Lock()

        def one(pair_id: str) -> dict:
            return run_condition(condition, backend, bundles[pair_id], max_steps=args.max_steps,
                                 expert_steps=args.expert_steps, drop_tools=tuple(args.drop_tools))

        errors = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(one, i): i for i in todo}
            for n, future in enumerate(as_completed(futures), 1):
                pair_id = futures[future]
                try:
                    rec = future.result()
                except Exception as exc:  # zaznamená sa a pokračuje; pár sa pri ďalšom behu zopakuje
                    print(f"  [{n}/{len(todo)}] {pair_id}: CHYBA {exc}", flush=True)
                    errors += 1
                    # 149135: vLLM spadol (CUDA illegal memory access) a zvyšok behu len zbieral
                    # „Connection refused“. Po niekoľkých chybách za sebou koniec s kódom 3 —
                    # job-skript server reštartuje a beh pokračuje od hotových párov.
                    if errors >= args.max_errors:
                        print(f"  {errors} chýb za sebou — koniec (server?)", flush=True)
                        pool.shutdown(wait=False, cancel_futures=True)
                        sys.exit(3)
                    continue
                errors = 0
                # čas dokončenia: pri páde vLLM sa podľa neho nájdu odpovede tesne pred pádom
                # (149767: poškodené generovanie pred „illegal memory access“)
                rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                with lock, out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok = "✓" if rec["cleaned"] == bool(rec["label"]) else "✗"
                print(f"  [{n}/{len(todo)}] {pair_id:<22} {rec['kind']:<16} {ok} cleaned={rec['cleaned']!s:<5} "
                      f"tools={len(rec['tool_calls'])} {rec['seconds']:>5}s", flush=True)


if __name__ == "__main__":
    main()
