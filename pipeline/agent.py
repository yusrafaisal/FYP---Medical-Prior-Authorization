"""Verify-and-fix agent loop for one indication (and for the routing section).

Nothing in here knows about any specific drug, payer or policy. Every step works
from the policy text itself:

    draft (already done by extract.py)
      -> AUDIT   free, deterministic: which source items look unrepresented, which numbers are missing
      -> VERIFY  one independent model call, item by item: lists exact defects with quotes
      -> FIX     one model call that changes only what the defects name
      -> GUARD   keep the fix only if it did not lose anything (see fix_is_safe)
      -> repeat, at most `max_fix_rounds` times, stop early once VERIFY finds nothing
      -> whatever is left is returned as `unresolved` for a human to look at

The functions here are plain and take/return plain data, so the same steps can be
wrapped as nodes of a LangGraph graph later without rewriting them.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field

from pipeline import llm_client, normalize

# gpt-5-mini list prices per 1M tokens, same constants run_payer.py uses.
PRICE_PER_1M_INPUT = 0.25
PRICE_PER_1M_OUTPUT = 2.00


def cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return prompt_tokens / 1e6 * PRICE_PER_1M_INPUT + completion_tokens / 1e6 * PRICE_PER_1M_OUTPUT


class Budget:
    """Shared across all threads of one run. Stops further agent calls once the limit is hit."""

    def __init__(self, limit_usd: float | None):
        self.limit = limit_usd
        self.spent = 0.0
        self._lock = threading.Lock()

    def add(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.spent += cost_usd(prompt_tokens, completion_tokens)

    def exceeded(self) -> bool:
        return self.limit is not None and self.spent >= self.limit


@dataclass
class Defect:
    kind: str
    quote: str
    detail: str
    criterion_id: str | None = None

    def short(self) -> str:
        where = f" [{self.criterion_id}]" if self.criterion_id else ""
        return f"{self.kind}{where}: {self.quote!r} -- {self.detail}"


@dataclass
class AgentOutcome:
    raw: dict
    notes: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    changed: bool = False


# ----------------------------------------------------------------------------------------------
# AUDIT: free checks, no model
# ----------------------------------------------------------------------------------------------
_MARKER = re.compile(r"^\s*(?:\d+|[a-z]|[ivx]+)[.)]\s*$", re.IGNORECASE)
_LABEL = re.compile(r"^\s*(?:Initial|Reauthorization|Continuation|Covered Doses?|Coverage Period|"
                    r"Approval Duration|ICD-10|Meets medical necessity)\b.*", re.IGNORECASE)
_SKIP_ITEM = re.compile(r"^\s*(?:ICD-10|Coverage Period|Approval Duration|Initial|Reauthorization|Continuation|Meets medical necessity)\b",
                        re.IGNORECASE)
_STOP = set("the and for with that this are not have has been from will used use their such any one more than "
            "patient member must each other when which also into upon only both either whom".split())
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*\d)")


def split_source_items(text: str) -> list[str]:
    """Break an indication's text into its numbered/lettered items and labelled blocks."""
    items: list[list[str]] = [[]]
    for line in text.splitlines():
        if _MARKER.match(line) or _LABEL.match(line):
            items.append([])
            if _LABEL.match(line):
                items[-1].append(line.strip())
            continue
        if line.strip():
            items[-1].append(line.strip())
    return [" ".join(i) for i in items if i]


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 4 and w not in _STOP}


def audit(source_text: str, raw: dict) -> list[str]:
    """Cheap hints for the verifier. Not errors on their own: they point at where to look."""
    blob = json.dumps(raw.get("criteria_sets", []), ensure_ascii=False)
    have_words = _words(blob)
    have_numbers = set(_NUMBER.findall(blob))
    hints: list[str] = []
    for item in split_source_items(source_text):
        if _SKIP_ITEM.match(item):
            continue
        words = _words(item)
        if words and len(words & have_words) / len(words) < 0.6:
            hints.append(f"source item may be missing or weakened: {item[:160]!r}")
        missing = [n for n in _NUMBER.findall(item) if n not in have_numbers]
        if missing:
            hints.append(f"number(s) {sorted(set(missing))} in source item not found in output: {item[:120]!r}")
    return hints


# ----------------------------------------------------------------------------------------------
# VERIFY
# ----------------------------------------------------------------------------------------------
VERIFY_SYSTEM = """You are an independent auditor of a structured extraction of an insurance coverage policy. \
You are given ONE indication's source text and the criteria tree that was extracted from it. You did not write \
the tree. Work through the source text ITEM BY ITEM (every numbered or lettered line, every sub-list, every \
"Covered Doses" block, every initial and every reauthorization block) and check each against the tree.

Report a DEFECT only for one of these kinds:
- missing: a requirement in the text has no criterion in the tree.
- dropped_alternative: the text allows an alternative ("or contraindication", "or intolerable side effect", \
"or a medical reason why ...") that the criterion does not keep.
- wrong_logic: the AND/OR structure differs from the text (alternatives placed under ALL, required items placed \
under ANY, a nested sub-list flattened or lost, two options joined by "or" split into separate required items).
- changed_value: a number, unit, age, timeframe, dose, frequency, drug name or example differs from the text.
- wrong_scope: a requirement sits in the wrong phase (initial vs continuation), or the text applies it to a phase \
where the tree lacks it.
- weaker_meaning: the criterion's wording means something weaker or different from the text.

Do NOT report: naming or id style, parameter key names, criticality labels, page numbers, the authorization \
duration, the ICD-10 code list, or text that is only connective ("-AND-", numbering, headers).
The hints below come from a cheap automatic check and may be wrong; confirm each against the text before \
reporting it.

Return ONLY this JSON object, no prose:
{"defects": [{"kind": "<one of the kinds>", "quote": "verbatim 3-25 words from the SOURCE TEXT", \
"criterion_id": "the closest criterion_id in the tree, or null", "detail": "one sentence: what the tree should say"}]}
If you find none, return {"defects": []}."""


def _strip_sources(node):
    """Tree for the model without page/section noise."""
    if isinstance(node, dict):
        return {k: _strip_sources(v) for k, v in node.items() if k != "source"}
    if isinstance(node, list):
        return [_strip_sources(x) for x in node]
    return node


def verify(source_text: str, raw: dict, hints: list[str], model: str, label: str) -> tuple[list[Defect], llm_client.LLMResult]:
    user = (
        f"Indication: {label}\n\nSOURCE TEXT:\n{source_text}\n\n"
        f"EXTRACTED TREE (criteria_sets):\n{json.dumps(_strip_sources(raw.get('criteria_sets', [])), ensure_ascii=False)}\n\n"
        "AUTOMATIC HINTS:\n" + ("\n".join(f"- {h}" for h in hints) if hints else "- none")
    )
    data, result = llm_client.call_json(VERIFY_SYSTEM, user, model=model, max_tokens=8192, context="agent_verify")
    defects = []
    for item in (data.get("defects", []) if isinstance(data, dict) else []):
        if isinstance(item, dict) and item.get("quote"):
            defects.append(Defect(kind=str(item.get("kind", "missing")), quote=str(item["quote"]),
                                  detail=str(item.get("detail", "")), criterion_id=item.get("criterion_id")))
    return defects, result


# ----------------------------------------------------------------------------------------------
# FIX
# ----------------------------------------------------------------------------------------------
FIX_SUFFIX = """

A separate auditor compared your previous output with the source text and found these DEFECTS:
{defects}

Return the FULL corrected JSON object (same format as above). Change ONLY what is needed to resolve these \
defects. Every criterion that was already correct must stay exactly as it was: same criterion_id, same \
description, same parameters, and no source_quote (omit source_quote for unchanged criteria). For every criterion \
you add or change, include a source_quote copied exactly from the source text. Do not remove any criterion unless a \
defect says it is wrong. Do not add a new criteria_set unless a whole initial or continuation block is missing.

Your previous criteria_sets:
{previous}"""


def build_fix_call(system_base: str, name: str, source_text: str, raw: dict, defects: list[Defect]) -> tuple[str, str]:
    system = system_base + FIX_SUFFIX.format(
        defects="\n".join(f"- {d.short()}" for d in defects),
        previous=json.dumps(_strip_sources(raw.get("criteria_sets", [])), ensure_ascii=False),
    )
    return system, f"Indication: {name}\n\nSource text:\n{source_text}"


def _descriptions(raw: dict) -> list[str]:
    out = []
    for cs in raw.get("criteria_sets", []) or []:
        for c in normalize._walk(cs.get("root")):
            out.append(str(c.get("description", "")).strip())
    return out


def fix_is_safe(before: dict, after: dict, min_preserved: float = 0.85) -> tuple[bool, str]:
    """Accept a fix only if it did not shrink the criteria list and kept (almost) every criterion's wording.
    This is what stops a 'repair' from quietly rewriting things that were already right."""
    n_before, n_after = normalize.count_criteria(before), normalize.count_criteria(after)
    if n_after < n_before:
        return False, f"fewer criteria ({n_after} < {n_before})"
    old = _descriptions(before)
    new = set(_descriptions(after))
    kept = sum(1 for d in old if d in new)
    if old and kept / len(old) < min_preserved:
        return False, f"only {kept}/{len(old)} original criteria kept unchanged"
    return True, ""


def restore_sources(before: dict, after: dict) -> None:
    """Criteria the fixer left unchanged come back without a page. Copy the original `source` for any
    criterion whose id and description are identical, so they are not re-grounded (or lost)."""
    old = {}
    for cs in before.get("criteria_sets", []) or []:
        for c in normalize._walk(cs.get("root")):
            old[(c.get("criterion_id"), str(c.get("description", "")).strip())] = c.get("source")
    for cs in after.get("criteria_sets", []) or []:
        for c in normalize._walk(cs.get("root")):
            key = (c.get("criterion_id"), str(c.get("description", "")).strip())
            if not c.get("source_quote") and key in old and old[key] is not None:
                c["source"] = old[key]


# ----------------------------------------------------------------------------------------------
# Routing section (benefit_routing): one combined verify+fix call
# ----------------------------------------------------------------------------------------------
ROUTING_REFINE_SYSTEM = """You audit a structured summary of the ADMINISTRATIVE part of an insurance drug policy \
(benefit routing, site of care, billing). You get the source text and the summary JSON. Compare them item by item.

Look for: a sentence or rule in the text that is not in the summary; wording that was shortened so a condition or \
phrase was lost (for example "despite receiving premedication such as ...", "Subsequent doses will require ...", \
"Supporting Documentation must be submitted"); a list whose nesting was flattened (an item that introduces its \
own "one of the following" sub-list must keep its sub-items under it, in "one_of"); a number or date that differs.

Return ONLY this JSON object:
{"defects": [{"quote": "verbatim 3-25 words from the source", "detail": "one sentence"}],
 "corrected": <the FULL summary JSON, same keys as given, fixed for those defects; copy everything that was \
already right word for word>}
If there are no defects, return {"defects": [], "corrected": null}."""


def refine_routing(routing_text: str, gate: dict, model: str, budget: Budget | None) -> AgentOutcome:
    out = AgentOutcome(raw=gate)
    if budget is not None and budget.exceeded():
        out.notes.append("routing check skipped: budget reached")
        return out
    user = f"SOURCE TEXT:\n{routing_text}\n\nSUMMARY JSON:\n{json.dumps(gate, ensure_ascii=False)}"
    data, result = llm_client.call_json(ROUTING_REFINE_SYSTEM, user, model=model, max_tokens=8192,
                                        context="agent_routing")
    out.prompt_tokens, out.completion_tokens = result.prompt_tokens, result.completion_tokens
    if budget is not None:
        budget.add(result.prompt_tokens, result.completion_tokens)
    defects = data.get("defects", []) if isinstance(data, dict) else []
    corrected = data.get("corrected") if isinstance(data, dict) else None
    if not defects or not isinstance(corrected, dict):
        return out
    # Safe only if no field the first draft had was emptied.
    for key, value in gate.items():
        if value not in (None, "", [], {}) and corrected.get(key) in (None, "", [], {}):
            out.notes.append(f"routing fix rejected: it emptied {key!r}")
            out.unresolved += [f"routing: {d.get('quote', '')!r} -- {d.get('detail', '')}" for d in defects if isinstance(d, dict)]
            return out
    out.raw = {**gate, **corrected}
    out.changed = True
    out.notes.append("routing fixed: " + "; ".join(str(d.get("detail", "")) for d in defects if isinstance(d, dict)))
    return out
