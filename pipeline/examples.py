"""Reference examples taken from human-verified rule records.

Why this exists: when a person hands a model one corrected rule record plus a new policy PDF, the model copies the
record's conventions (how an ANY group is built, which parameter keys a step-therapy or dosing criterion carries,
that every stated requirement is critical, that nothing is invented). This module does the same thing for the
pipeline: it reads every record in rule_records/sample_rule_records/, picks the one or two indications whose
wording is closest to the policy text being extracted, converts them into the exact JSON shape the extraction
prompt asks for, and puts them in the prompt.

Nothing here calls a model. Selection is plain word-overlap scoring, so it is free and gives the same answer
every run.

Leave-one-out: a sample record built from the very PDF being extracted is skipped (matched by the PDF's sha256),
otherwise the model would just copy its own answer back and every test on the three sample PDFs would look better
than it really is. For a brand-new PDF nothing is skipped.

Settings (environment variables, all optional):
  USE_EXAMPLES=0          turn the examples off (for an A/B comparison)
  SAMPLE_RECORDS_DIR=...  read samples from another folder
  EXAMPLE_MAX_TOKENS=...  total token budget for all examples in one prompt (default 9000)
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "rule_records" / "sample_rule_records"
DEFAULT_TOKEN_BUDGET = 9000
MAX_EXAMPLES = 2

_STOP = set(
    "the and for with that this are not have has been from will used use their such any one more than patient member "
    "must each other when which also into upon only both either whom following criteria therapy initial authorization "
    "will issued months month approval requires required documentation".split()
)


@dataclass
class Example:
    source_file: str          # sample record file name
    drug: str
    payer: str
    indication_id: str
    indication_name: str
    json_text: str            # compact JSON in the extraction output shape
    approx_tokens: int
    words: dict[str, int]     # word counts of the example's criterion descriptions
    n_criteria: int


def enabled() -> bool:
    return os.environ.get("USE_EXAMPLES", "1").strip().lower() not in ("0", "false", "no", "off")


def _approx_tokens(text: str) -> int:
    # Close enough for budgeting (JSON runs about 3.5 characters per token); avoids loading a tokenizer.
    return max(1, int(len(text) / 3.5))


def _words(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) >= 4 and w not in _STOP:
            out[w] = out.get(w, 0) + 1
    return out


def _first_words(text: str, n: int = 12) -> str:
    return " ".join(str(text).split()[:n])


def _convert_node(node: dict) -> dict:
    """One tree node of a finished record -> the shape the extraction prompt asks the model to return."""
    kind = node.get("node_type")
    if kind == "criterion":
        out = {
            "node_type": "criterion",
            "criterion_id": node.get("criterion_id"),
            "criterion_type": node.get("criterion_type"),
            "description": node.get("description"),
            "criticality": node.get("criticality", "critical"),
            "parameters": node.get("parameters") or {},
            # The finished records do not keep the quote the page was found with; the description is a close copy.
            "source_quote": _first_words(node.get("description", "")),
        }
        return out
    if kind == "group":
        return {"node_type": "group", "operator": node.get("operator"), "label": node.get("label"),
                "children": [_convert_node(c) for c in node.get("children", [])]}
    if kind == "select_by":
        return {"node_type": "select_by", "selector_key": node.get("selector_key"),
                "branches": {k: _convert_node(v) for k, v in (node.get("branches") or {}).items()},
                "notes": node.get("notes")}
    return node


def _walk_descriptions(node: dict):
    if node.get("node_type") == "criterion":
        yield str(node.get("description", ""))
    for c in node.get("children", []) or []:
        yield from _walk_descriptions(c)
    for c in (node.get("branches") or {}).values():
        yield from _walk_descriptions(c)


def _count_leaves(node: dict) -> int:
    if node.get("node_type") == "criterion":
        return 1
    return sum(_count_leaves(c) for c in node.get("children", []) or []) + sum(
        _count_leaves(c) for c in (node.get("branches") or {}).values())


def convert_indication(ind: dict) -> dict:
    """A finished indication -> extraction-output shape. Tier, phase and duration are replaced by placeholders:
    they come from the payer profile and from the policy text (and a deterministic step), so an example must not
    teach the model a tier name or a duration from a different payer."""
    sets = []
    phase_placeholder = {"initial": "<initial phase>", "continuation": "<continuation phase>"}
    for cs in ind.get("criteria_sets", []):
        sets.append({
            "tier": "<allowed tier>",
            "therapy_phase": phase_placeholder.get(cs.get("therapy_phase"), "<phase>"),
            "auth_duration_months": None, "auth_duration_unit": None, "auth_duration_doses": None,
            "root": _convert_node(cs["root"]),
        })
    return {
        "indication_name": ind.get("indication_name"),
        "coverage_status": "addressed",
        "icd10_codes": [],  # filled by a deterministic step from the text, never by the model
        "prescriber_specialties_accepted": ind.get("prescriber_specialties_accepted") or [],
        "criteria_sets": sets,
    }


@lru_cache(maxsize=4)
def _load(dir_str: str, mtime_key: float) -> tuple[Example, ...]:
    """Read and convert every sample record. Cached; the key includes the folder's newest file time so a
    newly added sample is picked up without restarting."""
    out: list[Example] = []
    for path in sorted(Path(dir_str).glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        src = rec.get("policy_source", {}) or {}
        drug = (rec.get("service", {}) or {}).get("drug_name", path.stem)
        payer = (rec.get("payer", {}) or {}).get("payer_name", "")
        for ind in rec.get("indications", []):
            if not ind.get("criteria_sets"):
                continue
            conv = convert_indication(ind)
            text = json.dumps(conv, ensure_ascii=False, separators=(",", ":"))
            desc = " ".join(d for cs in ind["criteria_sets"] for d in _walk_descriptions(cs["root"]))
            out.append(Example(
                source_file=path.name, drug=drug, payer=payer, indication_id=ind.get("indication_id", ""),
                indication_name=ind.get("indication_name", ""), json_text=text, approx_tokens=_approx_tokens(text),
                words=_words(desc + " " + ind.get("indication_name", "")),
                n_criteria=sum(_count_leaves(cs["root"]) for cs in ind["criteria_sets"]),
            ))
        # remember which PDF each file came from, for leave-one-out
        _SHA_BY_FILE[path.name] = src.get("document_sha256")
    return tuple(out)


_SHA_BY_FILE: dict[str, str | None] = {}


def load_examples(directory: str | Path | None = None) -> list[Example]:
    d = Path(directory or os.environ.get("SAMPLE_RECORDS_DIR") or DEFAULT_DIR)
    if not d.is_dir():
        return []
    newest = max((p.stat().st_mtime for p in d.glob("*.json")), default=0.0)
    return list(_load(str(d), newest))


def _score(source_words: dict[str, int], ex: Example, idf: dict[str, float]) -> float:
    """Cosine similarity of tf-idf word vectors. Words that appear in every sample count for little."""
    def vec(ws: dict[str, int]) -> dict[str, float]:
        return {w: (1 + math.log(c)) * idf.get(w, 1.0) for w, c in ws.items()}
    a, b = vec(source_words), vec(ex.words)
    num = sum(a[w] * b[w] for w in a.keys() & b.keys())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def select_examples(source_text: str, exclude_sha256: str | None = None, token_budget: int | None = None,
                    directory: str | Path | None = None) -> list[Example]:
    """The best-matching example, then the best match from a DIFFERENT sample record (different payer and
    drug teach different conventions), until the token budget is used. Deterministic."""
    if not enabled():
        return []
    budget = token_budget or int(os.environ.get("EXAMPLE_MAX_TOKENS", DEFAULT_TOKEN_BUDGET))
    pool = load_examples(directory)
    pool = [e for e in pool if not (exclude_sha256 and _SHA_BY_FILE.get(e.source_file) == exclude_sha256)]
    if not pool:
        return []
    n = len(pool)
    df: dict[str, int] = {}
    for e in pool:
        for w in e.words:
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((n + 1) / (c + 0.5)) + 0.2 for w, c in df.items()}
    sw = _words(source_text)
    ranked = sorted(pool, key=lambda e: (-_score(sw, e, idf), e.source_file, e.indication_id))

    chosen: list[Example] = []
    used = 0
    for e in ranked:
        if len(chosen) >= MAX_EXAMPLES:
            break
        if any(c.source_file == e.source_file for c in chosen):
            continue  # second example must come from a different record
        if used + e.approx_tokens > budget:
            continue
        chosen.append(e)
        used += e.approx_tokens
    return chosen


EXAMPLES_INTRO = """

REFERENCE EXAMPLES -- real, human-verified results for OTHER policies. They show the exact JSON shape, how \
"ONE of the following" lists become ANY groups, how alternatives ("or contraindication", "or a medical reason") stay \
inside one criterion, which parameter keys each criterion type carries, that every stated requirement is "critical", \
and that the same dosing / combination-exclusion criterion is repeated in the continuation set. Copy the STRUCTURE and \
the KEY NAMES. The drugs, numbers, ages, durations and wording in them belong to other policies: every criterion you \
write must come only from the source text below, never from these examples. Where an example shows "<allowed tier>" \
or "<initial phase>", use the real values allowed for THIS document (see the payer rules above). Write a criterion \
for every requirement in the source text, including ones the examples do not have.
"""


def build_examples_block(source_text: str, exclude_sha256: str | None = None) -> str:
    chosen = select_examples(source_text, exclude_sha256)
    if not chosen:
        return ""
    parts = [EXAMPLES_INTRO]
    for i, e in enumerate(chosen, 1):
        parts.append(f"\nREFERENCE EXAMPLE {i} ({e.drug}, {e.payer}; indication: {e.indication_name}):\n{e.json_text}\n")
    return "".join(parts)
