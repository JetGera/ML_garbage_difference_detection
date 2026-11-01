"""Konformná predikcia nad skóre hybridu: koľko odoslaní musí ísť na ručnú kontrolu?

Prečo to existuje
-----------------
Plán (plan.md §6.4) uvádza ako praktickú metriku **podiel prípadov, ktoré treba poslať
na ručnú kontrolu**, a doteraz ju nič nemeralo. Hybrid dnes rozhoduje vždy: skóre nad
0.15 je „upratané“, pod ním nie, a chyba ostane chybou. Pritom chyby ležia prevažne
blízko prahu, kde model nemá istotu — a práve tie by mal posúdiť človek.

Konformná predikcia z toho robí úlohu s garanciou. Namiesto jedného prahu sú dva a každý
sa kalibruje na inej triede:

  auto-prijatie     skóre vyššie, než aké dosahujú podvrhy     → „upratané“, body hneď
  auto-zamietnutie  skóre nižšie, než aké majú skutočné upratovania → „neupratané“
  medzi nimi        model nevie                              → ručná kontrola

Garancia platí po triedach (Mondrian): spomedzi podvrhov sa automaticky prijme najviac
α_prij, spomedzi poctivých upratovaní sa automaticky zamietne najviac α_zam — a to bez
ohľadu na to, v akom pomere sa triedy v prevádzke vyskytujú. Cena za garanciu je podiel
na ručnú kontrolu, a ten je výstupom tohto skriptu.

Brány (iné miesto, žiadny dôveryhodný odpad „pred“, záber mimo odpadu) nastavia skóre
na nulu bez ohľadu na to, čo sa stalo. Nula tak nesie tú istú informáciu pre poctivé
upratovanie aj pre podvrh a konformná metóda ich nerozlíši — preto sa brány počítajú
zvlášť, ako samostatná vrstva s dvomi politikami:

  review  zastavené bránou ide na ručnú kontrolu (garancia platí pre celú populáciu)
  retake  zastavené bránou je zamietnuté s výzvou prefotiť (dnešné správanie aplikácie)

Čo garancia NEZNAMENÁ
---------------------
  * Platí pre budúce prípady **zameniteľné** s kalibračnými. Negatívy sú tu prevažne
    syntetické podvrhy (zakreslenie, čiastočné upratanie, záber mimo odpadu); útočník,
    ktorý vymyslí iný druh podvrhu, pod garanciu nespadá. Konformná predikcia nie je
    odolná voči protivníkovi, ktorý sa prispôsobí.
  * Váhy fúzie boli ladené na časti týchto istých párov a detektor videl pri tréningu
    80 % scén. Skóre je teda na týchto dátach oddelené o niečo lepšie, než bude na
    nových. Čistá kalibrácia potrebuje páry nazbierané až po zmrazení detektora.
  * α je očakávaná miera cez výbery kalibračnej sady, nie horná hranica pre každý
    jeden výber. Pri ~33 negatívach, ktoré prejdú bránami, je najmenšie dosiahnuteľné
    α_prij ≈ 1/34 ≈ 0.03 — pod ním sa nedá automaticky prijať nič.

  * V kladnej triede je päť párov, ktorých „po“ nie je fotografia, ale snímka „pred“
    s odpadom vymazaným generatívnym modelom (scény 1, 3, 17, 65, 66). Z kalibrácie sa
    predvolene vyberajú a vyhodnocujú zvlášť ako útok (`--generated`).

Vyhodnotenie je leave-one-scene-out: pre každú scénu sa prahy spočítajú zo všetkých
ostatných scén a rozhoduje sa len o jej pároch. Scéna zahŕňa aj podvrhy vyrobené z jej
snímky „pred“, takže sa nekalibruje na dvojčati testovaného páru.

    python tools/conformal_review.py results/signals_r2/signals_*.json
    python tools/conformal_review.py results/signals_r2/signals_*.json --detail p16full0_r2
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PROJEKT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJEKT))
from launcher.hybrid_fusion import fuse  # noqa: E402
# Tá istá populácia ako `ablation.py`, `compare_verdicts.py` a číslo z `hybrid_check`.
from hybrid_population import (DERIVED, NEG_KINDS, drop_mirrored_extras,  # noqa: E402
                               excluded_ids, load_derived)

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

# Detektory kandidátov sa trénovali na dlaždiciach s `--train 0.8 --val 0.2`
# (jobs/p1_tiles.sh, jobs/p12_tiles.sh), rozdelenie podľa scény.
DETECTOR_SPLIT = (0.8, 0.2)
ALPHA_ACCEPT_GRID = (0.05, 0.10, 0.15, 0.20)
ALPHA_REJECT_GRID = (0.05, 0.10, 0.20)
OUT = _PROJEKT / "results" / "conformal" / "conformal_review.json"


@dataclass
class Item:
    id: str
    kind: str
    label: int
    score: float
    verdict: str
    gate: str        # "" | "scene" | "evidence" | "fov"
    group: str       # scéna, podľa snímky „pred“
    exposure: str    # train | val | bez masky | mimo — videl detektor snímku „pred“?


_SCENE_NUMBER = re.compile(r"^(\d+)")


def scene_group(record: dict) -> Tuple[str, str]:
    """(skupina pre leave-one-scene-out, vystavenie detektora).

    `Dataset/<N>` a `!masks_for_training/<N>` sú tá istá scéna — snímky „pred“ sú
    bajtovo zhodné (overené md5 pre 53–67). Keby boli v rôznych skupinách, kalibrovalo
    by sa na tej istej fotke, ktorá sa práve testuje. Z toho istého dôvodu `25 bad`
    a `25 easy` idú spolu.
    """
    parts = record["before"].replace("\\", "/").split("/")
    parent, folder = parts[-3], parts[-2]
    number = _SCENE_NUMBER.match(folder)
    if parent in ("!masks_for_training", "Dataset") and number:
        group = "scene/" + number.group(1)
    else:
        group = f"{parent}/{folder}"

    if parent == "!masks_for_training":
        exposure = _detector_split(folder)
    elif parent == "Dataset":
        # Extra páry z koreňa sú scény bez masky, takže ich snímku „pred“ detektor
        # pri tréningu nevidel (nemal by k nej značky). Ich „po“ mohlo ísť do
        # negatív, ak scéna padla do trénovacej časti.
        exposure = "bez masky"
    else:
        exposure = "mimo"
    return group, exposure


def _detector_split(folder: str) -> str:
    try:
        from build_custom_yolo_dataset import _scene_split  # potrebuje cv2
    except ImportError:  # pragma: no cover
        return "?"
    return _scene_split(folder, *DETECTOR_SPLIT)[0]


def load(path: Path) -> List[Item]:
    items: List[Item] = []
    for record in drop_mirrored_extras(json.loads(path.read_text(encoding="utf-8"))):
        signals = record.get("signals")
        if not signals or record.get("error"):
            continue
        kind = record.get("kind")
        if kind != "cleaned" and kind not in NEG_KINDS:
            continue
        label = int(record["label"])
        if label != (1 if kind == "cleaned" else 0):
            raise SystemExit(f"{path.name}: {record['id']} má značku {label} pri druhu {kind}")
        result = fuse(signals)
        gate = ("scene" if result.scene_mismatch else "evidence" if result.no_evidence
                else "fov" if result.out_of_frame else "")
        group, exposure = scene_group(record)
        items.append(Item(record["id"], kind, label, float(result.score), result.verdict,
                          gate, group, exposure))
    return items


def split_population(items: Sequence[Item], derived: Dict[str, dict], policy: str,
                     keep_identical: bool) -> Tuple[List[Item], List[Item]]:
    """(populácia na kalibráciu, generatívne páry vyňaté z nej).

    Generatívne „po“ (model vymazal odpad zo snímky „pred“) má v dátach obe značky:
    päť párov je v kladnej triede ako skutočné upratovanie, jeden v zápornej ako
    podvrh. Pre protipodvodovú vrstvu je to podvrh vždy, takže:

      exclude   vyňať z kalibrácie a vyhodnotiť zvlášť ako útok (predvolené)
      negative  preznačiť na podvrh a kalibrovať s nimi (pohľad „útočník to vie“)
      keep      nechať, ako sú označené (surová sada, na porovnanie)

    Páry, kde „po“ je bajtovo tá istá snímka ako „pred“, sa vyraďujú z toho istého
    dôvodu ako self-páry: skóre je na nich nulové analyticky, len nafúknu počet
    ľahkých negatív a tým posunú prah prijatia nadol.
    """
    identical_ids, generated_ids = excluded_ids(derived)
    population: List[Item] = []
    generated: List[Item] = []
    for it in items:
        if it.id in identical_ids and not keep_identical:
            continue
        if it.id in generated_ids and policy != "keep":
            if policy == "exclude":
                generated.append(it)
                continue
            it = dataclasses.replace(it, label=0, kind="generated")
        population.append(it)
    return population, generated


def rank_limit(alpha: float, n: int) -> int:
    """Koľko kalibračných bodov smie byť „extrémnejších“ než testovaný, aby trieda vypadla.

    Trieda sa z množiny vylúči, keď p = (počet ≥ + 1) / (n + 1) ≤ α, teda keď počet
    ≤ ⌊α(n + 1)⌋ − 1. Záporný výsledok znamená, že pri tomto n sa trieda vylúčiť nedá.
    """
    return math.floor(alpha * (n + 1) + 1e-9) - 1


def decide(score: float, cal_pos: Sequence[float], cal_neg: Sequence[float],
           alpha_accept: float, alpha_reject: float) -> str:
    """accept | reject | review | atypical pre pár, ktorý prešiel bránami.

    p-hodnoty sú konzervatívne: zhoda sa ráta v neprospech testovaného bodu, takže
    garancia platí aj pri mnohých rovnakých skóre (tu časté — veľa negatív má 0).
    """
    not_neg = sum(s >= score for s in cal_neg) <= rank_limit(alpha_accept, len(cal_neg))
    not_pos = sum(s <= score for s in cal_pos) <= rank_limit(alpha_reject, len(cal_pos))
    if not_neg and not not_pos:
        return "accept"
    if not_pos and not not_neg:
        return "reject"
    # Obe triedy vylúčené = skóre nevyzerá ani na jednu. Aj to je dôvod na človeka.
    return "atypical" if (not_neg and not_pos) else "review"


def thresholds(items: Sequence[Item], alpha_accept: float,
               alpha_reject: float) -> Tuple[Optional[float], Optional[float], int, int]:
    """Prahy pre nasadenie zo všetkých dát: prijať ak skóre > t_prij, zamietnuť ak < t_zam.

    t_prij = None: automaticky sa nedá prijať nič. t_zam = None: nedá sa nič zamietnuť.
    """
    pos = sorted(it.score for it in items if it.label == 1 and not it.gate)
    neg = sorted((it.score for it in items if it.label == 0 and not it.gate), reverse=True)
    k = rank_limit(alpha_accept, len(neg))
    m = rank_limit(alpha_reject, len(pos))
    t_accept = None if k < 0 else (neg[k] if k < len(neg) else -math.inf)
    t_reject = None if m < 0 else (pos[m] if m < len(pos) else math.inf)
    return t_accept, t_reject, len(pos), len(neg)


def leave_one_scene_out(items: Sequence[Item], alpha_accept: float,
                        alpha_reject: float) -> Dict[str, str]:
    by_group: Dict[str, List[Item]] = defaultdict(list)
    for it in items:
        by_group[it.group].append(it)
    decisions: Dict[str, str] = {}
    for group, members in by_group.items():
        cal = [it for it in items if it.group != group and not it.gate]
        cal_pos = [it.score for it in cal if it.label == 1]
        cal_neg = [it.score for it in cal if it.label == 0]
        for it in members:
            decisions[it.id] = ("gate" if it.gate else
                                decide(it.score, cal_pos, cal_neg, alpha_accept, alpha_reject))
    return decisions


def rates(items: Sequence[Item], decisions: Dict[str, str], prevalence: float) -> dict:
    counts = {1: Counter(), 0: Counter()}
    for it in items:
        counts[it.label][decisions[it.id]] += 1
    n1, n0 = sum(counts[1].values()), sum(counts[0].values())

    def share(label: int, *keys: str) -> float:
        total = n1 if label == 1 else n0
        return sum(counts[label][k] for k in keys) / total if total else 0.0

    review1 = share(1, "gate", "review", "atypical")
    review0 = share(0, "gate", "review", "atypical")
    return {
        "n_pos": n1, "n_neg": n0,
        "counts_pos": dict(counts[1]), "counts_neg": dict(counts[0]),
        "false_accept": share(0, "accept"),
        "false_reject_review": share(1, "reject"),
        "false_reject_retake": share(1, "reject", "gate"),
        "auto_accept_pos": share(1, "accept"),
        "review_pos": review1,
        "review_neg": review0,
        "review_mix": prevalence * review1 + (1 - prevalence) * review0,
        "review_mix_retake": (prevalence * share(1, "review", "atypical")
                              + (1 - prevalence) * share(0, "review", "atypical")),
    }


def upper_ci(k: int, n: int) -> float:
    """Horná hranica 95 % Clopper–Pearsonovho intervalu pre k/n."""
    if n == 0 or scipy_stats is None:
        return float("nan")
    return float(scipy_stats.binomtest(k, n).proportion_ci(0.95, method="exact").high)


def bootstrap_diff(items: Sequence[Item], dec_a: Dict[str, str], dec_b: Dict[str, str],
                   prevalence: float, rounds: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    """Párový bootstrap cez scény pre rozdiel podielu na kontrolu (B − A).

    Prevzorkúvajú sa celé scény, lebo páry jednej scény (upratanie + jej podvrhy)
    nie sú nezávislé. Prahy sa neprepočítavajú — nesie ich už leave-one-scene-out.
    """
    by_group: Dict[str, List[Item]] = defaultdict(list)
    for it in items:
        by_group[it.group].append(it)
    groups = sorted(by_group)
    rng = random.Random(seed)

    def review_share(sample: List[Item], dec: Dict[str, str]) -> float:
        pos = [it for it in sample if it.label == 1]
        neg = [it for it in sample if it.label == 0]
        if not pos or not neg:
            return float("nan")
        r1 = sum(dec[it.id] in ("gate", "review", "atypical") for it in pos) / len(pos)
        r0 = sum(dec[it.id] in ("gate", "review", "atypical") for it in neg) / len(neg)
        return prevalence * r1 + (1 - prevalence) * r0

    observed = review_share(list(items), dec_b) - review_share(list(items), dec_a)
    diffs = []
    for _ in range(rounds):
        sample = [it for g in (rng.choice(groups) for _ in groups) for it in by_group[g]]
        d = review_share(sample, dec_b) - review_share(sample, dec_a)
        if not math.isnan(d):
            diffs.append(d)
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs)) - 1]
    return observed, lo, hi


def fmt_t(value: Optional[float], none_text: str) -> str:
    if value is None:
        return none_text
    if math.isinf(value):
        return "všetko"
    return f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="signals_*.json")
    parser.add_argument("--alpha-accept", type=float, default=0.05,
                        help="hlavný bod: podiel podvrhov, ktoré smú prejsť automaticky")
    parser.add_argument("--alpha-reject", type=float, default=0.10,
                        help="hlavný bod: podiel poctivých upratovaní, ktoré smú byť zamietnuté")
    parser.add_argument("--prevalence", type=float, default=0.9,
                        help="predpokladaný podiel poctivých upratovaní medzi odoslaniami")
    parser.add_argument("--detail", default=None, help="model, pre ktorý vypísať celú mriežku α")
    parser.add_argument("--generated", choices=("exclude", "negative", "keep"), default="exclude",
                        help="čo s pármi, ktorých „po“ vyrobil generatívny model (viď split_population)")
    parser.add_argument("--keep-identical", action="store_true",
                        help="nechať páry s „po“ zhodným so snímkou „pred“")
    parser.add_argument("--derived", type=Path, default=DERIVED)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    derived = load_derived(args.derived)
    if not derived:
        print(f"POZOR: {args.derived} chýba — počíta sa na surovej sade vrátane generatívnych „po“.\n")

    runs: Dict[str, List[Item]] = {}
    attacks: Dict[str, List[Item]] = {}
    for path in args.paths:
        name = path.stem.removeprefix("signals_")
        runs[name], attacks[name] = split_population(load(path), derived, args.generated,
                                                     args.keep_identical)
    common = set.intersection(*({it.id for it in items} for items in runs.values()))
    runs = {name: [it for it in items if it.id in common] for name, items in runs.items()}
    first = next(iter(runs.values()))
    n_pos = sum(it.label == 1 for it in first)
    n_groups = len({it.group for it in first})
    n_identical = sum(1 for v in derived.values() if v.get("class") == "identical")
    identical_note = "ponechané" if args.keep_identical else f"vyradené ({n_identical})"
    print(f"spoločných párov: {len(common)} (upratovaní {n_pos}, podvrhov a neupratovaní "
          f"{len(common) - n_pos}), scén {n_groups}")
    print(f"generatívne „po“: {args.generated} ({len(next(iter(attacks.values())))} vyňatých z kalibrácie); "
          f"„po“ zhodné s „pred“: {identical_note}")
    print(f"hlavný bod: α_prij = {args.alpha_accept}, α_zam = {args.alpha_reject}, "
          f"predpokladaný podiel poctivých odoslaní π = {args.prevalence}\n")

    report: dict = {"generated_policy": args.generated, "keep_identical": args.keep_identical,
                    "alpha_accept": args.alpha_accept, "alpha_reject": args.alpha_reject,
                    "prevalence": args.prevalence, "n_items": len(common), "n_pos": n_pos,
                    "n_groups": n_groups, "models": {}}

    # --- 1. Brány: čo zastavia skôr, než sa skóre vôbec spočíta ---
    print("=== 1. Brány (skóre 0 bez ohľadu na zvyšok) ===\n")
    print(f"{'model':<16} {'upratovania zastavené':>22} {'  z toho miesto/dôkaz/záber':<28} "
          f"{'podvrhy zastavené':>18}")
    print("-" * 90)
    for name, items in runs.items():
        pos = [it for it in items if it.label == 1]
        neg = [it for it in items if it.label == 0]
        gp = Counter(it.gate for it in pos if it.gate)
        gn = sum(1 for it in neg if it.gate)
        split = f"{gp['scene']}/{gp['evidence']}/{gp['fov']}"
        print(f"{name:<16} {sum(gp.values()):>12} ({sum(gp.values()) / len(pos):>5.1%})   "
              f"{split:<28} {gn:>8} ({gn / len(neg):>5.1%})")
    print("\nZastavené upratovania sú poctiví používatelia, ktorým brána nedá body bez ohľadu")
    print("na prahy — pri politike `retake` je to spodná hranica falošného zamietnutia.")

    # --- 2. Hlavný bod pre všetky modely ---
    print(f"\n=== 2. Hlavný bod, leave-one-scene-out ===\n")
    head = (f"{'model':<16} {'t_prij':>7} {'t_zam':>7} {'fal.prij':>9} {'≤95%':>6} "
            f"{'fal.zam':>8} {'auto-prij':>10} {'kontrola':>9} {'kontrola':>9}")
    print(head)
    print(f"{'':<16} {'':>7} {'':>7} {'podvrhy':>9} {'':>6} {'upratov.':>8} "
          f"{'upratov.':>10} {'π=' + str(args.prevalence):>9} {'retake':>9}")
    print("-" * len(head))
    main_decisions: Dict[str, Dict[str, str]] = {}
    for name, items in runs.items():
        dec = leave_one_scene_out(items, args.alpha_accept, args.alpha_reject)
        main_decisions[name] = dec
        r = rates(items, dec, args.prevalence)
        t_acc, t_rej, n1g, n0g = thresholds(items, args.alpha_accept, args.alpha_reject)
        fa_k = r["counts_neg"].get("accept", 0)
        print(f"{name:<16} {fmt_t(t_acc, 'nikdy'):>7} {fmt_t(t_rej, 'nikdy'):>7} "
              f"{r['false_accept']:>9.1%} {upper_ci(fa_k, r['n_neg']):>6.1%} "
              f"{r['false_reject_review']:>8.1%} {r['auto_accept_pos']:>10.1%} "
              f"{r['review_mix']:>9.1%} {r['review_mix_retake']:>9.1%}")
        report["models"][name] = {"main": r, "t_accept": t_acc, "t_reject": t_rej,
                                  "n_pos_calibration": n1g, "n_neg_calibration": n0g}
    print("\nfal.prij = podiel VŠETKÝCH podvrhov prijatých automaticky (garancia: ≤ α_prij);")
    print("≤95% = horná hranica jeho 95 % intervalu (Clopper–Pearson) pri tomto počte podvrhov.")
    print("fal.zam = poctivé upratovania zamietnuté automaticky, bez tých, ktoré zastavila brána")
    print("(tie idú pri politike `review` na kontrolu). kontrola π = podiel všetkých odoslaní")
    print("na ručnú kontrolu pri π poctivých; retake = to isté, keď brány zamietajú s výzvou.")

    # Dnešné správanie na tej istej populácii — aby bolo vidieť, čo sa za kontrolu kupuje.
    print("\n--- dnes (jeden prah 0.15, bez ručnej kontroly) ---\n")
    print(f"{'model':<16} {'fal.prij':>9} {'fal.zam':>8}")
    print("-" * 36)
    for name, items in runs.items():
        pos = [it for it in items if it.label == 1]
        neg = [it for it in items if it.label == 0]
        fa = sum(it.verdict == "cleaned" for it in neg) / len(neg)
        fr = sum(it.verdict != "cleaned" for it in pos) / len(pos)
        report["models"][name]["today"] = {"false_accept": fa, "false_reject": fr}
        print(f"{name:<16} {fa:>9.1%} {fr:>8.1%}")

    # --- 3. Porovnanie modelov: kto potrebuje najmenej ľudskej práce pri tej istej garancii ---
    names = list(runs)
    best = min(names, key=lambda n: report["models"][n]["main"]["review_mix"])
    print(f"\n=== 3. Rozdiel podielu na kontrolu proti `{best}` (párový bootstrap cez scény) ===\n")
    print(f"{'model':<16} {'Δ kontrola':>11} {'95 % interval':>20}")
    print("-" * 50)
    for name in names:
        if name == best:
            continue
        obs, lo, hi = bootstrap_diff(runs[best], main_decisions[best], main_decisions[name],
                                     args.prevalence)
        mark = "*" if lo > 0 else " "
        report["models"][name]["review_diff_vs_best"] = {"best": best, "diff": obs, "lo": lo, "hi": hi}
        print(f"{name:<16} {obs:>+11.1%}   [{lo:>+7.1%}, {hi:>+7.1%}]{mark}")
    print("\n* interval nezahŕňa nulu. Bootstrap berie rozhodnutia z leave-one-scene-out ako dané,")
    print("  takže neráta s neistotou samotných prahov — interval je skôr úzky než široký.")

    # --- 4. Ktoré podvrhy prechádzajú a ktoré idú človeku ---
    print(f"\n=== 4. Podvrhy podľa druhu v hlavnom bode ===\n")
    kinds = [k for k in NEG_KINDS + ("generated",) if any(it.kind == k for it in first)]
    print(f"{'druh':<18} {'n':>3}  " + "  ".join(f"{n[:14]:>14}" for n in names))
    print(f"{'':<18} {'':>3}  " + "  ".join(f"{'prij/kontr/zam':>14}" for _ in names))
    print("-" * (24 + 16 * len(names)))
    for kind in kinds:
        cells = []
        for name in names:
            sub = [it for it in runs[name] if it.kind == kind]
            dec = Counter(main_decisions[name][it.id] for it in sub)
            review = dec["review"] + dec["atypical"] + dec["gate"]
            cells.append(f"{dec['accept']:>4}/{review:>4}/{dec['reject']:>4}")
        n = sum(it.kind == kind for it in first)
        print(f"{kind:<18} {n:>3}  " + "  ".join(f"{c:>14}" for c in cells))

    # --- 5. Celá mriežka α pre jeden model ---
    detail = args.detail if args.detail in runs else best
    items = runs[detail]
    print(f"\n=== 5. Mriežka α pre `{detail}` (kontrola pri π = {args.prevalence}) ===\n")
    print(f"{'α_prij':>7} {'α_zam':>6} {'t_prij':>7} {'t_zam':>7} {'fal.prij':>9} {'fal.zam':>8} "
          f"{'kontr.upr.':>11} {'kontr.podv.':>12} {'kontrola':>9} {'retake':>7}")
    print("-" * 94)
    grid = []
    for a_acc in ALPHA_ACCEPT_GRID:
        for a_rej in ALPHA_REJECT_GRID:
            dec = leave_one_scene_out(items, a_acc, a_rej)
            r = rates(items, dec, args.prevalence)
            t_acc, t_rej, _, _ = thresholds(items, a_acc, a_rej)
            grid.append({"alpha_accept": a_acc, "alpha_reject": a_rej, "t_accept": t_acc,
                         "t_reject": t_rej, **r})
            print(f"{a_acc:>7.2f} {a_rej:>6.2f} {fmt_t(t_acc, 'nikdy'):>7} {fmt_t(t_rej, 'nikdy'):>7} "
                  f"{r['false_accept']:>9.1%} {r['false_reject_review']:>8.1%} "
                  f"{r['review_pos']:>11.1%} {r['review_neg']:>12.1%} {r['review_mix']:>9.1%} "
                  f"{r['review_mix_retake']:>7.1%}")
    report["grid"] = {"model": detail, "rows": grid}
    print("\nkontr.upr. / kontr.podv. = podiel upratovaní / podvrhov poslaných človeku (vrátane brán).")
    print("Tieto dva stĺpce nezávisia od π; pre iný pomer: kontrola = π·upr. + (1 − π)·podv.")

    # --- 5b. Je poradie modelov stabilné, alebo ho určuje zvolené α? ---
    print(f"\n=== 5b. Podiel na kontrolu (π = {args.prevalence}) pre všetky modely ===\n")
    print(f"{'α_prij':>7} {'α_zam':>6}  " + "  ".join(f"{n[:12]:>12}" for n in names) + "   najmenej")
    print("-" * (17 + 14 * len(names) + 12))
    winners = Counter()
    for a_acc in ALPHA_ACCEPT_GRID:
        for a_rej in ALPHA_REJECT_GRID:
            shares = {n: rates(runs[n], leave_one_scene_out(runs[n], a_acc, a_rej),
                               args.prevalence)["review_mix"] for n in names}
            low = min(shares.values())
            top = [n for n in names if shares[n] - low < 1e-9]
            winners.update(top)
            print(f"{a_acc:>7.2f} {a_rej:>6.2f}  " + "  ".join(f"{shares[n]:>12.1%}" for n in names)
                  + "   " + ", ".join(t[:12] for t in top))
    print("\nnajmenej kontroly v bunkách mriežky: "
          + ", ".join(f"{n} {c}×" for n, c in winners.most_common()))
    report["grid_winners"] = dict(winners)

    # --- 6. Kto zastavuje poctivé upratovania ---
    print(f"\n=== 6. Poctivé upratovania zastavené bránou ===\n")
    stopped = {n: {it.id: it.gate for it in runs[n] if it.label == 1 and it.gate} for n in names}
    every = set.intersection(*(set(v) for v in stopped.values()))
    for gate, label in (("scene", "iné miesto"), ("evidence", "bez dôkazu"), ("fov", "mimo záberu")):
        in_all = sorted(i for i in every if stopped[names[0]][i] == gate)
        some = sorted({i for v in stopped.values() for i, g in v.items() if g == gate} - set(in_all))
        print(f"{label:<12} u všetkých: {', '.join(in_all) or '—'}")
        if some:
            print(f"{'':<12} len u niektorých: {', '.join(some)}")
    print("\nBrána „iné miesto“ nezávisí od detektora, takže jej chyby sú spoločné všetkým modelom.")

    # --- 7. Citlivosť: videl detektor snímku „pred“ pri tréningu? ---
    print(f"\n=== 7. Citlivosť: upratovania podľa toho, či detektor videl scénu ({detail}) ===\n")
    print(f"{'scény':<26} {'n':>3} {'brána':>7} {'medián skóre':>13} {'auto-prij':>10}")
    print("-" * 64)
    main_dec = main_decisions[detail]
    labels_exposure = (("train", "tréningové (maska, 80 %)"), ("val", "validačné (maska, 20 %)"),
                       ("bez masky", "bez masky (nevidel)"))
    groups_exp = {}
    for key, label in labels_exposure:
        sub = [it for it in items if it.label == 1 and it.exposure == key]
        if not sub:
            continue
        groups_exp[key] = sub
        passed = [it.score for it in sub if not it.gate]
        gated = sum(1 for it in sub if it.gate)
        accepted = sum(main_dec[it.id] == "accept" for it in sub) / len(sub)
        med = statistics.median(passed) if passed else float("nan")
        print(f"{label:<26} {len(sub):>3} {gated / len(sub):>7.1%} {med:>13.3f} {accepted:>10.1%}")
    seen = groups_exp.get("train", [])
    unseen = groups_exp.get("val", []) + groups_exp.get("bez masky", [])
    if scipy_stats is not None and seen and unseen:
        s_seen = [it.score for it in seen if not it.gate]
        s_unseen = [it.score for it in unseen if not it.gate]
        mw = scipy_stats.mannwhitneyu(s_seen, s_unseen, alternative="two-sided")
        table = [[sum(1 for it in seen if it.gate), sum(1 for it in seen if not it.gate)],
                 [sum(1 for it in unseen if it.gate), sum(1 for it in unseen if not it.gate)]]
        fisher = scipy_stats.fisher_exact(table)
        print(f"\nvidené ({len(seen)}) proti nevideným ({len(unseen)}):")
        print(f"  skóre po bránach, Mann–Whitney p = {mw.pvalue:.3f} "
              f"(medián {statistics.median(s_seen):.3f} proti {statistics.median(s_unseen):.3f})")
        print(f"  podiel zastavených bránou, Fisher p = {fisher.pvalue:.3f}")
        report["exposure"] = {"seen": len(seen), "unseen": len(unseen), "mw_p": float(mw.pvalue),
                              "fisher_p": float(fisher.pvalue)}
    print("Ak by bolo skóre na nevidených scénach citeľne horšie, prahy z tejto sady by boli pre")
    print("nové scény príliš optimistické.")

    # --- 8. Generatívne „po“ ako útok ---
    attack_ids = sorted({it.id for items in attacks.values() for it in items})
    if attack_ids:
        print(f"\n=== 8. Generatívne „po“ vyňaté z kalibrácie: ako by dopadli (hlavný bod) ===\n")
        print(f"{'pár':<18} {'značka':>7}  " + "  ".join(f"{n[:16]:>16}" for n in names))
        print(f"{'':<18} {'':>7}  " + "  ".join(f"{'skóre rozhodnutie':>16}" for _ in names))
        print("-" * (28 + 18 * len(names)))
        passed = Counter()
        report["attacks"] = {}
        for attack_id in attack_ids:
            cells = []
            label = "?"
            for name in names:
                it = next((a for a in attacks[name] if a.id == attack_id), None)
                if it is None:
                    cells.append(f"{'—':>16}")
                    continue
                label = it.label
                if it.gate:
                    decision = "brána"
                else:
                    cal = [c for c in runs[name] if c.group != it.group and not c.gate]
                    decision = decide(it.score, [c.score for c in cal if c.label == 1],
                                      [c.score for c in cal if c.label == 0],
                                      args.alpha_accept, args.alpha_reject)
                if decision == "accept":
                    passed[name] += 1
                report["attacks"].setdefault(attack_id, {})[name] = {
                    "score": it.score, "decision": decision, "today": it.verdict}
                cells.append(f"{it.score:>6.3f} {decision:>9}")
            print(f"{attack_id:<18} {label:>7}  " + "  ".join(f"{c:>16}" for c in cells))
        print("\nprijaté automaticky: " + ", ".join(f"{n} {passed[n]}/{len(attacks[n])}" for n in names))
        print("značka = ako je pár označený v dátach (1 = „upratané“). Pre protipodvodovú vrstvu")
        print("sú to podvrhy všetky: „po“ nie je fotografia, ale snímka „pred“ s vymazaným odpadom.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                   default=lambda v: None if v is None else str(v)), encoding="utf-8")
    print(f"\nuložené {args.out}")


if __name__ == "__main__":
    main()
