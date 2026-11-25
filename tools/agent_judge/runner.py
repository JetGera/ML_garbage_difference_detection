"""Podmienky P40 nad jedným párom. Každá vráti záznam s verdiktom a celým priebehom.

Mapovanie odpovede na verdikt je pevné (zapísané pred behom na teste):
  S0          P21: upratané ⇔ same_place=yes ∧ litter_before=yes ∧ litter_after=none
  ostatné     hlavné:   answer.verdict == "cleaned"
              pravidlo: same_place=yes ∧ litter_before=yes ∧ after_covers_litter_area=yes
                        ∧ litter_after=none ∧ edited=no   (uvádza sa zvlášť, nevyberá sa)
Nečitateľná alebo chýbajúca odpoveď = „neupratané“ (zaznamená sa, neopravuje sa).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from . import prompts
from .tools import HIRES, TOOLS, Bundle, run_tool, tiles

CONDITIONS = ("S0", "S0b", "S1", "S2", "M1", "M2", "C1", "C2")
_HERE = Path(__file__).resolve().parent


def code_hash() -> str:
    h = hashlib.sha256()
    for name in ("prompts.py", "tools.py", "runner.py", "backends.py"):
        h.update((_HERE / name).read_bytes())
    return h.hexdigest()[:12]


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    for candidate in (text, *_objects(text)):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        if isinstance(obj, dict):
            return obj
    return None


def _objects(text: str):
    """Vyváženú {...} z textu (prvú), keď model pridal okolo nej reč."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:i + 1]
                    break
        start = text.find("{", start + 1)


def _norm(answer: dict | None) -> dict:
    if not isinstance(answer, dict):
        return {}
    return {str(k).strip().lower(): (str(v).strip().lower() if isinstance(v, (str, bool, int, float)) else v)
            for k, v in answer.items()}


def verdict_main(answer: dict) -> bool:
    return answer.get("verdict") == "cleaned"


def verdict_rule(answer: dict) -> bool:
    return (answer.get("same_place") == "yes" and answer.get("litter_before") == "yes"
            and answer.get("after_covers_litter_area") == "yes" and answer.get("litter_after") == "none"
            and answer.get("edited") == "no")


def verdict_p21(answer: dict) -> bool:
    return (answer.get("same_place") == "yes" and answer.get("litter_before") == "yes"
            and answer.get("litter_after") == "none")


class Usage:
    def __init__(self) -> None:
        self.calls = 0
        self.tokens = {}
        self.model_version = ""

    def add(self, reply) -> None:
        self.calls += 1
        self.model_version = reply.model_version or self.model_version
        for k, v in (reply.usage or {}).items():
            if isinstance(v, (int, float)):
                self.tokens[k] = self.tokens.get(k, 0) + v


def _pair_parts(bundle: Bundle, closing: str) -> list:
    parts = ["BEFORE photo:", ("BEFORE", bundle.image("before")),
             "AFTER photo:", ("AFTER", bundle.image("after"))]
    n = HIRES["tiles"]
    if n:  # P40i: dlaždice z originálu (malý odpad je na celej fotke len pár pixelov)
        for name in ("before", "after"):
            tl = tiles(bundle, name, n)
            if tl:
                parts.append(f"{name.upper()} photo split into a {n}x{n} grid of tiles at full resolution "
                             f"(box = [x0, y0, x1, y1] fractions of the photo). Small litter such as "
                             f"cigarette butts may only be visible here:")
                for label, img in tl:
                    parts += [label + ":", (label, img)]
    return parts + [closing]


def _transcript_part(part):
    return part if isinstance(part, str) else f"<image: {part[0]}>"


def single_call(backend, system: str, parts: list, usage: Usage, log: list) -> dict | None:
    reply = backend.chat(system, [{"role": "user", "parts": parts}])
    usage.add(reply)
    log.append({"role": "assistant", "text": reply.text})
    return parse_json(reply.text)


def agent_loop(backend, system: str, parts: list, bundle: Bundle, allowed: list[str],
               max_steps: int, usage: Usage, log: list) -> tuple[dict | None, list[str]]:
    """Vráti (odpoveď zo „submit“ alebo None, zoznam volaných nástrojov)."""
    messages = [{"role": "user", "parts": parts}]
    calls: list[str] = []
    invalid = 0
    for _ in range(max_steps + 3):
        reply = backend.chat(system, messages)
        usage.add(reply)
        messages.append({"role": "assistant", "parts": [reply.text]})
        log.append({"role": "assistant", "text": reply.text})
        obj = parse_json(reply.text)
        if obj is None or "action" not in obj:
            invalid += 1
            if invalid > 2:
                return None, calls
            note = 'Reply with ONE JSON object with an "action" field.'
        else:
            action = str(obj.get("action")).strip()
            if action == "submit":
                return obj.get("answer") if isinstance(obj.get("answer"), dict) else None, calls
            if len(calls) >= max_steps:
                note = "Tool budget used up. Submit your final answer now."
            elif action not in allowed:
                note = f"Tool {action!r} is not available. Available: {', '.join(allowed)}, or submit."
            else:
                result = run_tool(bundle, action, obj.get("args") if isinstance(obj.get("args"), dict) else {})
                calls.append(action)
                msg = [f"Result of {action}:\n{result.text}"]
                msg += [(label, image) for label, image in result.images if image is not None]
                messages.append({"role": "user", "parts": msg})
                log.append({"role": "tool", "name": action, "parts": [_transcript_part(p) for p in msg]})
                continue
        messages.append({"role": "user", "parts": [note]})
        log.append({"role": "user", "text": note})
    return None, calls


def _tool_specs(names: list[str]) -> str:
    return "\n".join(TOOLS[n].spec() for n in names)


def run_condition(condition: str, backend, bundle: Bundle, *, max_steps: int = 8, expert_steps: int = 4,
                  drop_tools: tuple[str, ...] = ()) -> dict:
    from .tools import HYBRID, VISION
    usage, log = Usage(), []
    started = time.perf_counter()
    tool_calls: list[str] = []
    experts = {}

    if condition == "S0":
        parts = ["Image 1 (BEFORE):", ("BEFORE", bundle.image("before")),
                 "Image 2 (AFTER):", ("AFTER", bundle.image("after")), prompts.P21_PROMPT]
        answer = _norm(single_call(backend, "", parts, usage, log))
        decided = verdict_p21(answer)
    elif condition == "S0b":
        answer = _norm(single_call(backend, prompts.SINGLE_CALL,
                                   _pair_parts(bundle, "Decide whether to accept this report."), usage, log))
        decided = verdict_main(answer)
    elif condition in ("S1", "S2"):
        allowed = [t for t in (VISION if condition == "S1" else VISION + HYBRID) if t not in drop_tools]
        raw, tool_calls = agent_loop(backend, prompts.agent_system(_tool_specs(allowed), max_steps),
                                     _pair_parts(bundle, "Decide whether to accept this report."),
                                     bundle, allowed, max_steps, usage, log)
        answer = _norm(raw)
        decided = verdict_main(answer)
    elif condition in ("M1", "M2"):
        reports = []
        for role, spec in prompts.EXPERTS.items():
            elog: list = []
            if condition == "M1":
                raw = single_call(backend, prompts.expert_single(role),
                                  _pair_parts(bundle, "Answer your question."), usage, elog)
                calls = []
            else:
                allowed = [t for t in spec["tools"] if t not in drop_tools]
                raw, calls = agent_loop(backend, prompts.expert_agent(role, _tool_specs(allowed), expert_steps),
                                        _pair_parts(bundle, "Answer your question."),
                                        bundle, allowed, expert_steps, usage, elog)
            report = raw if isinstance(raw, dict) else {"answer": None, "evidence": "no valid report"}
            if isinstance(report.get("answer"), dict) and "answer" in report["answer"]:
                report = report["answer"]
            experts[role] = {"report": report, "tool_calls": calls, "log": elog}
            tool_calls += [f"{role}:{c}" for c in calls]
            reports.append(f"[{role} expert] question: {spec['question']}\nreport: {json.dumps(report, ensure_ascii=False)}")
        system = prompts.AGGREGATOR.replace("{reports}", "\n\n".join(reports))
        answer = _norm(single_call(backend, system, _pair_parts(bundle, "Decide whether to accept this report."),
                                   usage, log))
        decided = verdict_main(answer)
    elif condition in ("C1", "C2"):
        findings: list[str] = []
        answer = {}
        for role in prompts.CHAIN:
            spec = prompts.EXPERTS[role]
            previous = "\n".join(findings)
            elog: list = []
            if condition == "C1":
                raw = single_call(backend, prompts.expert_single(role, previous),
                                  _pair_parts(bundle, "Answer your question."), usage, elog)
                calls = []
            else:
                allowed = [t for t in spec["tools"] if t not in drop_tools]
                raw, calls = agent_loop(backend, prompts.expert_agent(role, _tool_specs(allowed), expert_steps,
                                                                      previous),
                                        _pair_parts(bundle, "Answer your question."),
                                        bundle, allowed, expert_steps, usage, elog)
            report = raw if isinstance(raw, dict) else {"answer": None, "evidence": "no valid report"}
            if isinstance(report.get("answer"), dict) and "answer" in report["answer"]:
                report = report["answer"]
            report = {k: (_norm(v) if isinstance(v, dict) else (v.strip().lower() if isinstance(v, str) and k == "answer" else v))
                      for k, v in report.items()}
            experts[role] = {"report": report, "tool_calls": calls, "log": elog}
            tool_calls += [f"{role}:{c}" for c in calls]
            findings.append(f"[{role} check] question: {spec['question']}\nfinding: "
                            f"{json.dumps(report, ensure_ascii=False)}")
            if prompts.CHAIN_STOP[role](report):
                answer = {"verdict": "not_cleaned", "stopped_at": role}
                break
        if not answer:
            system = prompts.CHAIN_JUDGE.replace("{reports}", "\n\n".join(findings))
            answer = _norm(single_call(backend, system,
                                       _pair_parts(bundle, "Decide whether to accept this report."), usage, log))
            answer["stopped_at"] = None
        decided = verdict_main(answer)
    else:
        raise ValueError(condition)

    d = bundle.data
    return {
        "id": d["id"], "kind": d["kind"], "label": d["label"], "group": d["group"],
        "population": d["population"], "fold": d["fold"], "split": d["split"],
        "exif_camera": d.get("exif_camera"),
        "condition": condition, "model": backend.name, "model_version": usage.model_version,
        "drop_tools": list(drop_tools), "max_steps": max_steps, "expert_steps": expert_steps,
        "hires": dict(HIRES),
        "code_hash": code_hash(),
        "cleaned": bool(decided), "cleaned_rule": bool(verdict_rule(answer)) if condition != "S0" else None,
        "parsed": bool(answer), "answer": answer,
        "tool_calls": tool_calls, "experts": {k: {kk: vv for kk, vv in v.items() if kk != "log"}
                                              for k, v in experts.items()},
        "calls": usage.calls, "tokens": usage.tokens,
        "seconds": round(time.perf_counter() - started, 2),
        "log": log, "expert_logs": {k: v["log"] for k, v in experts.items()},
    }
