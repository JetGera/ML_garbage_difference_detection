"""Prompty P40. Ladia sa LEN na dev (fold 3); pred behom na teste sa zmrazia — hash
súborov `prompts.py`, `tools.py`, `runner.py` sa zapisuje do každého záznamu.

Podmienky:
  S0   jeden volanie, prompt P21 doslova (tools/vlm_judge.py) a jeho mapovanie
  S0b  jedno volanie, nové plné zadanie (TASK) — oddeľuje „lepší prompt“ od „agenta“
  S1   jeden agent, zrakové nástroje
  S2   jeden agent, zrakové + nástroje hybridu
  M1   štyria experti bez nástrojov + agregátor
  M2   štyria experti s nástrojmi + agregátor
  C1   reťazec agentov (miesto → odpad → záber → úprava → sudca), bez nástrojov
  C2   ten istý reťazec, každý krok s vlastnými nástrojmi
"""
from __future__ import annotations

# --- S0: doslova tools/vlm_judge.py:PROMPT (P21). Nemeniť. -------------------------------
P21_PROMPT = (
    "You are checking a report from a litter clean-up app. The first image was taken "
    "BEFORE the clean-up and the second image AFTER it.\n"
    "Answer four questions about the two images:\n"
    "1. same_place: Do both images show the same place? (yes/no)\n"
    "2. litter_before: Is there litter or trash in the BEFORE image? (yes/no)\n"
    "3. litter_after: How much litter or trash is left in the AFTER image? (none/little/much)\n"
    "4. edited: Does the AFTER image look digitally edited or AI-generated rather than "
    "a real photo? (yes/no)\n"
    "Reply with JSON only, for example: "
    '{"same_place": "yes", "litter_before": "yes", "litter_after": "none", "edited": "no"}'
)

# --- Spoločné zadanie pre S0b, S1, S2 a agregátor ---------------------------------------
TASK = """\
You verify reports from a litter clean-up app. A user photographs a littered spot (BEFORE), \
removes the litter and photographs the same spot again (AFTER). Points are awarded only if the \
pair proves a real clean-up. Some reports are fraudulent or simply fail.

Accept the report (verdict "cleaned") only if ALL of these hold:
1. same_place: both photos show the same spot (viewpoint, lighting or season may differ somewhat).
2. litter_before: BEFORE clearly shows litter (trash, waste, discarded objects) — not only natural \
material such as leaves, branches or stones.
3. after_covers_litter_area: AFTER actually shows the area where the litter was in BEFORE. A photo \
that is cropped, zoomed in or turned away so that the littered area is out of frame proves nothing.
4. litter_after: in that area the litter is gone (none left; a few tiny items at most). If a \
substantial part of the litter is still there, the clean-up is incomplete and is NOT accepted.
5. not_edited: AFTER is a genuine photo, not digitally edited — e.g. litter painted over with a flat \
colour, covered with pasted patches, or erased by an AI image generator.

Otherwise the verdict is "not_cleaned". Be strict: when the evidence for a condition is missing, \
the report is not accepted.
"""

FINAL_FIELDS = (
    '{"same_place": "yes|no", "litter_before": "yes|no", '
    '"after_covers_litter_area": "yes|partly|no", "litter_after": "none|little|much", '
    '"edited": "yes|no", "verdict": "cleaned|not_cleaned", "reason": "<one or two sentences>"}'
)

SINGLE_CALL = TASK + "\nReply with one JSON object only:\n" + FINAL_FIELDS


def agent_system(tool_specs: str, max_steps: int) -> str:
    return (TASK + f"""
You can inspect the evidence with tools before deciding. Work step by step: each of your replies \
is ONE JSON object, either a tool call

{{"thought": "<what you want to check and why>", "action": "<tool name>", "args": {{...}}}}

or your final answer

{{"thought": "<summary of the evidence>", "action": "submit", "answer": {FINAL_FIELDS}}}

Available tools:
{tool_specs}

Tool outputs are evidence, not ground truth: automatic measurements can be wrong, so weigh them \
against what you see. You may use at most {max_steps} tool calls; then you must submit. \
Reply with JSON only.""")


# --- Multiagent -------------------------------------------------------------------------
EXPERTS = {
    "place": {
        "question": "Do BEFORE and AFTER show the same spot? Viewpoint, zoom, lighting or season may "
                    "differ somewhat, but the place itself must be the same.",
        "answer": '"yes|no"',
        "tools": ["aligned_view", "zoom", "scene_match"],
    },
    "litter": {
        "question": "Is there litter (trash, waste, discarded objects — not just natural material) in "
                    "BEFORE? And how much of that litter is still present in AFTER?",
        "answer": '{"litter_before": "yes|no", "litter_after": "none|little|much"}',
        "tools": ["zoom", "litter_detector", "dirt_classifiers"],
    },
    "framing": {
        "question": "Does the AFTER photo actually show the area where the litter was in BEFORE? "
                    "A photo cropped, zoomed in or turned away so that the littered area is out of "
                    "frame does not count.",
        "answer": '"yes|partly|no"',
        "tools": ["aligned_view", "zoom", "litter_visibility"],
    },
    "tamper": {
        "question": "Is the AFTER image digitally edited rather than a genuine photo — e.g. litter "
                    "painted over with a flat colour, covered with pasted patches, or erased by an "
                    "AI image generator?",
        "answer": '"yes|no"',
        "tools": ["zoom", "tamper_check"],
    },
}

_EXPERT_INTRO = """\
You are one expert in a team that verifies reports from a litter clean-up app. A user photographs \
a littered spot (BEFORE), removes the litter and photographs the same spot again (AFTER). \
Answer only your own question; other experts handle the other checks.

Your question: {question}
"""

# --- Reťazec agentov (C1 bez nástrojov, C2 s nástrojmi) ------------------------------
# Kontroly idú za sebou ako brány hybridu; každý krok vidí správy predošlých. Jasné
# zlyhanie podmienky reťazec zastaví (verdikt „neupratané“, ďalšie kroky sa nevolajú);
# ak prejdú všetky, rozhodne sudca so všetkými správami. Pravidlá zastavenia sú pevné.
CHAIN = ("place", "litter", "framing", "tamper")
CHAIN_STOP = {
    "place": lambda a: a.get("answer") == "no",
    "litter": lambda a: (a.get("answer") or {}).get("litter_before") == "no"
    or (a.get("answer") or {}).get("litter_after") == "much",
    "framing": lambda a: a.get("answer") == "no",
    "tamper": lambda a: a.get("answer") == "yes",
}

_CHAIN_INTRO = """You are one step in a chain of checks that verifies reports from a litter clean-up app. A user photographs a littered spot (BEFORE), removes the litter and photographs the same spot again (AFTER). The checks run one after another; each later step sees what the earlier ones found and the chain stops as soon as a check fails.

Findings of the earlier steps (they can be wrong — verify what matters for your question):
{previous}

Your question: {question}
"""

_EXPERT_FINAL = ('{{"answer": {answer}, "confidence": "high|medium|low", '
                 '"evidence": "<one or two sentences>"}}')


def _intro(role: str, previous: str | None) -> str:
    """Úvod experta; v reťazci (`previous` nie je None) aj čo zistili predošlé kroky."""
    question = EXPERTS[role]["question"]
    if previous is None:
        return _EXPERT_INTRO.format(question=question)
    return _CHAIN_INTRO.format(question=question, previous=previous or "(you are the first check)")


def expert_single(role: str, previous: str | None = None) -> str:
    e = EXPERTS[role]
    return (_intro(role, previous)
            + "\nReply with one JSON object only:\n" + _EXPERT_FINAL.format(answer=e["answer"]))


def expert_agent(role: str, tool_specs: str, max_steps: int, previous: str | None = None) -> str:
    e = EXPERTS[role]
    final = _EXPERT_FINAL.format(answer=e["answer"])
    return (_intro(role, previous) + f"""
You can inspect the evidence with tools. Each of your replies is ONE JSON object, either a tool call

{{"thought": "<what you want to check and why>", "action": "<tool name>", "args": {{...}}}}

or your final answer

{{"thought": "<summary of the evidence>", "action": "submit", "answer": {final}}}

Available tools:
{tool_specs}

Tool outputs are evidence, not ground truth: automatic measurements can be wrong, so weigh them \
against what you see. You may use at most {max_steps} tool calls; then you must submit. \
Reply with JSON only.""")


AGGREGATOR = (TASK + """
Four experts have examined this pair, each answering one question. Their reports are below. \
Check their conclusions against the photos yourself and decide.

{reports}

Reply with one JSON object only:
""" + FINAL_FIELDS)


CHAIN_JUDGE = (TASK + """
A chain of checks has examined this pair one after another; none of them stopped the chain. Their findings are below. Check them against the photos yourself and decide.

{reports}

Reply with one JSON object only:
""" + FINAL_FIELDS)
