"""Indication discovery and criteria extraction, wired to the v2 foundation.

Fixes, relative to extract_generic.py's current behavior:
- No known_indication_ids seeded into the prompt (bug #2) -- indications are
  discovered purely from the text the chunker already isolated as the
  coverage-criteria section, using the detected payer template, not a fixed
  40,000-char window of the whole document.
- The payer profile's tier_vocabulary/phase_vocabulary/duration_convention/
  special_logic are passed into the SAME call that builds the criteria tree
  (bug #3 -- hints never reached this call before).
- The model never invents a page number. It returns a short verbatim
  source_quote per criterion; the code locates that quote in the actual
  chunk text and resolves the real page from pipeline.ingest's offset map
  (bug #5). A quote that can't be found verbatim is flagged, not trusted.
- Every call goes through pipeline.llm_client, which checks finish_reason
  and never returns a silently truncated completion (bug #1).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pipeline import llm_client, token_guard
from pipeline.ingest import Document
from pipeline.payer_profile import DetectedTemplate

DISCOVER_SYSTEM = """You read insurance drug-coverage policy text and list every distinct \
disease/indication the policy actually sets coverage criteria for.

Rules:
- Only list indications that are ACTUALLY PRESENT in the given text. Never guess or add \
one because it is common for this drug elsewhere.
- Do not retype the criteria. For each indication, return a short verbatim quote (3-12 \
words, copied exactly, not paraphrased) of its heading or opening line, so the code can \
locate it in the source text.
- indication_id must be a short lowercase snake_case slug you make up from the indication \
name (e.g. "rheumatoid_arthritis", "atopic_dermatitis").

Return ONLY this JSON object, no prose: \
{"indications": [{"indication_id": "...", "indication_name": "...", "heading_quote": "..."}]}"""


@dataclass
class DiscoveredIndication:
    indication_id: str
    indication_name: str
    heading_quote: str


def discover_indications(text: str, model: str, max_tokens: int = 8192) -> tuple[list[DiscoveredIndication], llm_client.LLMResult]:
    if not token_guard.fits_budget(text, max_tokens=60_000):
        raise token_guard.ChunkTooLargeError(
            f"Coverage-criteria text is {token_guard.count_tokens(text)} tokens; "
            "split it with token_guard.split_to_budget before calling discover_indications "
            "instead of truncating it."
        )

    raw, result = llm_client.call_json(
        DISCOVER_SYSTEM, text, model=model, max_tokens=max_tokens, context="discover_indications"
    )
    if not isinstance(raw, dict) or "indications" not in raw:
        raise ValueError(f"Expected a JSON object with an 'indications' array, got: {raw!r}")

    discovered = [
        DiscoveredIndication(
            indication_id=item["indication_id"],
            indication_name=item["indication_name"],
            heading_quote=item.get("heading_quote", ""),
        )
        for item in raw["indications"]
    ]
    return discovered, result


CRITERIA_SYSTEM_TEMPLATE = """You read ONE indication's coverage-criteria text from an insurance \
drug policy and build its criteria tree exactly as structured below. Do not retype or \
summarize the source text as free narrative -- model its actual logical structure.

Tree node shapes (every node is one of these three, by "node_type"):
1. {{"node_type": "group", "operator": "ALL" | "ANY", "label": "...", "children": [node, ...]}}
2. {{"node_type": "criterion", "criterion_id": "short_snake_case", "criterion_type": "<one of: {criterion_types}>", \
"description": "...", "criticality": "critical" | "supporting", "parameters": {{...}}, "source_quote": "3-15 words copied \
EXACTLY from the given text, used to locate the real page -- never paraphrase this field"}}
{select_by_shape}

Payer rules for THIS document (follow exactly, do not override with your own judgment):
- Tier values allowed: {tier_rule}
- Therapy-phase values allowed: {phase_rule}
- Duration convention: {duration_rule}
{special_logic_rule}

IMPORTANT -- completeness: emit one criteria_sets entry for EVERY (tier x phase) combination that \
actually appears in the text, not just the first one. If the text has both an initial/first-time \
block AND a separate continuation/renewal/reauthorization block, your criteria_sets array MUST have \
one entry for each -- never stop after the first block.

Return ONLY this JSON object, no prose:
{{"indication_name": "...", "coverage_status": "addressed", "icd10_codes": ["..."], \
"prescriber_specialties_accepted": ["..."], \
"criteria_sets": [{{"tier": ..., "therapy_phase": ..., "auth_duration_months": ..., \
"auth_duration_unit": "months"|"plan_year"|"dose_count"|"weeks"|null, "auth_duration_doses": ..., \
"root": <a node from above>}}, "... one more entry per additional tier/phase block found ..."]}}"""


def _tier_rule(template: dict) -> str:
    vocab = template.get("tier_vocabulary", [])
    if not vocab:
        return 'this payer has no tier distinction -- always use "medically_necessary"'
    return f"exactly one of {vocab}, per the two separate blocks this payer writes per indication"


def _phase_rule(template: dict) -> str:
    vocab = template.get("phase_vocabulary", [])
    if not vocab:
        return "this payer has no initial/continuation split -- emit exactly one criteria_set with therapy_phase=null"
    return f"exactly one of {vocab} per criteria_set"


def _duration_rule(template: dict) -> str:
    convention = template.get("duration_convention")
    if convention == "plan_year":
        return (
            'if the text says "plan year" or gives no explicit number, set '
            'auth_duration_unit="plan_year" and auth_duration_months=null -- NEVER guess 12'
        )
    if convention == "dose_count":
        return 'if the text gives a dose count (e.g. "4 doses"), set auth_duration_unit="dose_count" and auth_duration_doses accordingly'
    return "use the exact number of months/weeks stated in the text; never guess a duration that is not explicitly stated"


def _select_by_shape_and_rule(template: dict) -> tuple[str, str]:
    special_logic = template.get("special_logic", [])
    if "part_b_d_branch" not in special_logic:
        return "", ""
    detail = template.get("special_logic_detail", {}).get("part_b_d_branch", {})
    shape = (
        '3. {"node_type": "select_by", "selector_key": "benefit_part", '
        '"branches": {"part_b": node, "part_d": node}, "notes": "..."} '
        "-- use this ONLY when the text splits a criterion into mutually exclusive "
        "Part B vs Part D requirements; put any waiver/exception footnote text in \"notes\"."
    )
    rule = f"- Part B/D branching: {detail.get('description', '')}"
    return shape, rule


def build_criteria_prompt(detected: DetectedTemplate) -> str:
    from pipeline.schema import CRITERION_TYPES

    template = detected.template
    select_by_shape, select_by_rule = _select_by_shape_and_rule(template)
    return CRITERIA_SYSTEM_TEMPLATE.format(
        criterion_types=", ".join(CRITERION_TYPES),
        select_by_shape=select_by_shape,
        tier_rule=_tier_rule(template),
        phase_rule=_phase_rule(template),
        duration_rule=_duration_rule(template),
        special_logic_rule=select_by_rule,
    )


@dataclass
class GroundingIssue:
    criterion_id: str
    quote: str
    message: str


def resolve_sources(node: dict, document: Document, chunk_start: int, chunk_text: str,
                     section_label: str, issues: list[GroundingIssue]) -> None:
    """Walk a raw (pre-pydantic) tree dict in place, turning each criterion's
    source_quote into a real {page, section} by locating the quote inside
    the chunk it actually came from. A quote that isn't found verbatim is
    left page=None and recorded as a grounding issue instead of guessed."""
    node_type = node.get("node_type")
    if node_type == "criterion":
        quote = node.pop("source_quote", "") or ""
        page = None
        if quote:
            local_idx = chunk_text.find(quote)
            if local_idx != -1:
                page = document.page_for_offset(chunk_start + local_idx)
            else:
                issues.append(GroundingIssue(
                    criterion_id=node.get("criterion_id", "?"),
                    quote=quote,
                    message="source_quote not found verbatim in the source chunk",
                ))
        else:
            issues.append(GroundingIssue(
                criterion_id=node.get("criterion_id", "?"),
                quote="",
                message="no source_quote returned for this criterion",
            ))
        node["source"] = {"page": page, "section": section_label, "policy": None}
    elif node_type == "group":
        for child in node.get("children", []):
            resolve_sources(child, document, chunk_start, chunk_text, section_label, issues)
    elif node_type == "select_by":
        for branch in node.get("branches", {}).values():
            resolve_sources(branch, document, chunk_start, chunk_text, section_label, issues)


def extract_criteria_for_indication(
    document: Document, chunk, detected: DetectedTemplate, indication_name: str,
    model: str, max_tokens: int = 8192,
) -> tuple[dict, list[GroundingIssue], llm_client.LLMResult]:
    if not token_guard.fits_budget(chunk.text, max_tokens=60_000):
        raise token_guard.ChunkTooLargeError(
            f"Chunk for indication {indication_name!r} is {token_guard.count_tokens(chunk.text)} "
            "tokens -- split it before extraction instead of truncating."
        )

    system = build_criteria_prompt(detected)
    if not getattr(chunk, "bounded", True):
        # This slice's own boundaries couldn't be located, so it's the whole
        # shared chunk -- it may contain other indications' text too. Without
        # this warning the model has extracted a neighboring indication's
        # criteria under the wrong name (seen in testing).
        system += (
            f"\n\nCAUTION: the source text below may contain content for indications OTHER than "
            f'"{indication_name}" mixed in (its own section boundary could not be located). Extract '
            f'ONLY criteria that are explicitly about "{indication_name}" -- if a requirement clearly '
            f"belongs to a different disease/indication, leave it out entirely."
        )
    user = f"Indication: {indication_name}\n\nSource text:\n{chunk.text}"

    raw, result = llm_client.call_json(
        system, user, model=model, max_tokens=max_tokens,
        context=f"extract_criteria_for_indication[{indication_name}]",
    )
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object for indication {indication_name!r}, got {type(raw)}")

    issues: list[GroundingIssue] = []
    for cs in raw.get("criteria_sets", []):
        root = cs.get("root")
        if root:
            resolve_sources(root, document, chunk.start, chunk.text, indication_name, issues)

    return raw, issues, result
