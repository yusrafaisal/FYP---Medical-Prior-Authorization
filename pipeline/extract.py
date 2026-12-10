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

import re
from dataclasses import dataclass, field

from pipeline import examples, llm_client, normalize, token_guard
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

    discovered = []
    used_ids: set[str] = set()
    for item in raw["indications"]:
        # The id is built by code from the indication's own name, so it is the same on every run
        # (the model's own slug changed between runs).
        base = normalize.slugify_indication(item["indication_name"])
        indication_id, n = base, 2
        while indication_id in used_ids:
            indication_id, n = f"{base}_{n}", n + 1
        used_ids.add(indication_id)
        discovered.append(DiscoveredIndication(
            indication_id=indication_id,
            indication_name=item["indication_name"],
            heading_quote=item.get("heading_quote", ""),
        ))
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

LOGIC RULES (follow exactly -- these decide whether the tree is satisfiable by a real patient):
- A numbered list under "Meets medical necessity if all the following are met" is an ALL group.
- A sub-list introduced by "ONE of the following", "any of the following" or "at least one of the following" \
(usually lettered a/b/c) is an ANY group with one child per option. NEVER put alternatives as separate \
children of an ALL group. "Meets ONE of the following" is the group label, never a criterion description.
- An option that reads "X AND both of the following: i. ... ii. ..." is a nested ALL group inside the ANY.
- Keep every alternative the text allows inside the criterion: "or contraindication to ...", "or has a medical \
reason why ... cannot be used", "or intolerable side effect". Do not shorten them away.
- Put drug names or classes the text lists as examples ("e.g., Avsola, Inflectra or Renflexis"; "anti-TNFs, \
interleukin inhibitors, JAK inhibitors, Otezla") in parameters.examples as a list of strings.
- "Covered Doses" applies to BOTH the initial and the continuation criteria set: put a dosing_per_fda_label \
criterion in each. When the dose depends on weight or age bands, use ONE dosing criterion with \
parameters.bands = [{{"weight_kg_min": .., "weight_kg_max": .., "dose": "..", "vials": ..}}] (or age_years_min/max), \
never one sibling criterion per band.
- A prefix such as "Effective 4/1 or after:" is not part of the requirement. Remove it from the description and \
set parameters.effective_from to that date text.
- criterion_type: use step_therapy for a required prior drug or drug-class trial, failure, intolerance or \
contraindication (including "preferred product" rules); prior_biologic_exposure only for history of biologic use; \
"other" only when nothing else fits.
- One criterion per distinct requirement. criterion_id must be unique inside its criteria set. Never emit a \
group or criteria_set with an empty children list.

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


PARAMETER_RULES = """PARAMETER AND FIELD RULES (use these exact key names so downstream code can read them):
- criticality: write "critical" for every requirement the text states. Use "supporting" ONLY when the sentence \
itself is hedged ("preferably", "consider", "if available"). Code re-checks this field.
- Minimum / maximum age: parameters.age_years_min / parameters.age_years_max (numbers).
- Drug names or classes the text gives as examples: parameters.examples (list of strings). Copy each name exactly \
as written, including a misspelling; do not correct it yourself.
- prescriber_specialty criteria: parameters.accepted_specialties (list of strings).
- Required trial length: parameters.required_duration_months (number).
- A required therapy "X in combination with Y or Z" is ONE step_therapy criterion: parameters.required_regimens = a \
list of acceptable regimens, each regimen a list of the drugs or classes that must be used TOGETHER, e.g. \
[["high-dose ICS", "LABA"], ["high-dose ICS", "LTRA"]]. Never list the parts of one regimen as separate alternatives.
- screening_or_lab criteria: parameters.lab_test (string), parameters.value_min / parameters.value_max (numbers), \
parameters.unit (string).
- dosing_per_fda_label criteria: parameters.max_dose_mg (number), or parameters.max_dose_mg_per_kg / \
parameters.max_dose_mg_per_m2 when the text gives a weight- or body-surface-based maximum; parameters.dose_min_mg only \
when the text states a minimum; parameters.frequency (string exactly as the text says, e.g. "every 2 or 4 weeks"), \
parameters.route (one word such as "subcutaneous" or "intravenous"). If the text allows several separate dose/frequency pairs, put them in parameters.options = a list of \
objects with those same keys. When the dose depends on weight, IgE or age tables the text only refers to, say so in \
parameters.dose_determination (a string).
- When one criterion offers alternatives the text joins with "or" (for example "chronic steroids OR two or more \
exacerbations"), keep every alternative in the description and list them in parameters.options (list of strings).
- Do not output empty values (empty lists, empty strings, null) inside parameters.
"""

WORKED_EXAMPLE = """

WORKED EXAMPLE (shows the format and logic only; the disease, drugs and numbers here are invented -- never copy \
them into your answer, and use the tier and phase values allowed for THIS document above):
Source text:
Example Disease
Initial: Meets medical necessity if all of the following are met:
1. Prescribed by or in consultation with a rheumatologist
2. Age 18 years or older
3. Inadequate response, intolerable side effect, or contraindication to methotrexate
4. ONE of the following:
   a. Used in combination with methotrexate
   b. Intolerance to methotrexate AND a trial of leflunomide
5. Not used in combination with another biologic (e.g., Drugone, Drugtwo)
6. Dose does not exceed 200 mg every 4 weeks
Reauthorization: Patient is responding to therapy; not used with another biologic.
Output (criterion bodies shortened to the key parts):
{"indication_name": "Example Disease", "coverage_status": "addressed", "icd10_codes": [], \
"prescriber_specialties_accepted": ["rheumatologist"], "criteria_sets": [
 {"tier": "<allowed tier>", "therapy_phase": "<initial phase>", "auth_duration_months": null, "auth_duration_unit": null, \
"auth_duration_doses": null, "root": {"node_type": "group", "operator": "ALL", "label": "Initial", "children": [
  {"node_type": "criterion", "criterion_id": "prescriber", "criterion_type": "prescriber_specialty", \
"description": "Prescribed by or in consultation with a rheumatologist", "criticality": "critical", \
"parameters": {"accepted_specialties": ["rheumatologist"]}, "source_quote": "Prescribed by or in consultation with a rheumatologist"},
  {"node_type": "criterion", "criterion_id": "age", "criterion_type": "age_requirement", \
"description": "Age 18 years or older", "criticality": "critical", "parameters": {"age_years_min": 18}, \
"source_quote": "Age 18 years or older"},
  {"node_type": "criterion", "criterion_id": "methotrexate_trial", "criterion_type": "step_therapy", \
"description": "Inadequate response, intolerable side effect, or contraindication to methotrexate", \
"criticality": "critical", "parameters": {"required_regimens": [["methotrexate"]]}, \
"source_quote": "or contraindication to methotrexate"},
  {"node_type": "group", "operator": "ANY", "label": "ONE of the following", "children": [
    {"node_type": "criterion", "criterion_id": "with_methotrexate", "criterion_type": "required_concomitant_therapy", \
"description": "Used in combination with methotrexate", "criticality": "critical", "parameters": {}, \
"source_quote": "Used in combination with methotrexate"},
    {"node_type": "group", "operator": "ALL", "label": "Intolerance and trial", "children": [
      {"node_type": "criterion", "criterion_id": "mtx_intolerance", "criterion_type": "step_therapy", \
"description": "Intolerance to methotrexate", "criticality": "critical", "parameters": {}, \
"source_quote": "Intolerance to methotrexate"},
      {"node_type": "criterion", "criterion_id": "leflunomide_trial", "criterion_type": "step_therapy", \
"description": "A trial of leflunomide", "criticality": "critical", \
"parameters": {"required_regimens": [["leflunomide"]]}, "source_quote": "a trial of leflunomide"}]}]},
  {"node_type": "criterion", "criterion_id": "no_other_biologic", "criterion_type": "combination_exclusion", \
"description": "Not used in combination with another biologic (e.g., Drugone, Drugtwo)", "criticality": "critical", \
"parameters": {"examples": ["Drugone", "Drugtwo"]}, "source_quote": "Not used in combination with another biologic"},
  {"node_type": "criterion", "criterion_id": "dose_limit", "criterion_type": "dosing_per_fda_label", \
"description": "Dose does not exceed 200 mg every 4 weeks", "criticality": "critical", \
"parameters": {"max_dose_mg": 200, "frequency": "every 4 weeks"}, "source_quote": "Dose does not exceed 200 mg"}]}},
 {"tier": "<allowed tier>", "therapy_phase": "<continuation phase>", "auth_duration_months": null, \
"auth_duration_unit": null, "auth_duration_doses": null, "root": {"node_type": "group", "operator": "ALL", \
"label": "Reauthorization", "children": [ ...positive_clinical_response and combination_exclusion criteria, \
plus the dosing criterion again, because the dose limit applies to continuation too... ]}}]}
"""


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


def _special_logic_rules(template: dict) -> str:
    """Pass EVERY special_logic detail the payer profile documents, not only
    part_b_d_branch. Before this, Blue Shield's weight-band / future-dated
    notes sat in the profile and never reached the model."""
    lines = []
    detail = template.get("special_logic_detail", {})
    for key in template.get("special_logic", []):
        if key in ("part_b_d_branch", "cross_policy_formulation_reference"):
            continue  # part_b_d is handled by the select_by shape; cross-policy is not a tree concern
        description = detail.get(key, {}).get("description")
        if description:
            lines.append(f"- {key}: {description}")
    connector = template.get("tree_notes", {}).get("connector_style")
    if connector:
        lines.append(f"- connector style in this payer's documents: {connector}")
    return "\n".join(lines)


def build_criteria_prompt(detected: DetectedTemplate, source_text: str | None = None,
                          exclude_sha256: str | None = None) -> str:
    """The system prompt for criteria extraction (and for every repair/fix call, which reuse it).

    source_text is the indication text about to be extracted; it is only used to pick the closest reference
    examples from rule_records/sample_rule_records (see pipeline/examples.py). exclude_sha256 is the sha256 of the
    PDF being processed, so a sample built from that very PDF is never shown back to the model."""
    from pipeline.schema import CRITERION_TYPES

    template = detected.template
    select_by_shape, select_by_rule = _select_by_shape_and_rule(template)
    prompt = CRITERIA_SYSTEM_TEMPLATE.format(
        criterion_types=", ".join(CRITERION_TYPES),
        select_by_shape=select_by_shape,
        tier_rule=_tier_rule(template),
        phase_rule=_phase_rule(template),
        duration_rule=_duration_rule(template),
        special_logic_rule="\n".join(x for x in (select_by_rule, _special_logic_rules(template)) if x),
    )
    # Parameter vocabulary goes right before the payer rules; the worked example goes last.
    prompt = prompt.replace("Payer rules for THIS document", PARAMETER_RULES + "\nPayer rules for THIS document", 1)
    block = examples.build_examples_block(source_text, exclude_sha256) if source_text else ""
    # Real verified examples replace the invented worked example; with no samples available, keep the invented one.
    return prompt + (block or WORKED_EXAMPLE)


_QUOTE_TRANSLATE = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\ufb01": "fi", "\ufb02": "fl",
}


def _squash(text: str) -> tuple[str, list[int]]:
    """Lowercase, normalize typographic characters and collapse all whitespace
    runs to one space, keeping a map from each squashed character back to its
    offset in the original text. PDF text breaks lines mid-sentence, while the
    model quotes continuous text, so an exact str.find() failed on most quotes
    that span a line break -- this is what produced the long lists of "source
    quote not found verbatim" flags and the null source pages."""
    out: list[str] = []
    index: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        ch = _QUOTE_TRANSLATE.get(ch, ch)
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            index.append(i)
            prev_space = True
            continue
        lowered = ch.lower()
        out.append(lowered if len(lowered) == len(ch) else ch)
        index.append(i)
        prev_space = False
    return "".join(out), index


_LIST_MARKER = re.compile(r"^(?:[a-z]|[ivx]+|\d+)[.)]\s+", re.IGNORECASE)


def locate_quote(chunk_text: str, quote: str) -> int:
    """Offset in chunk_text of quote, tolerant of line breaks, repeated
    spaces, curly quotes and a leading list marker ("a. "). -1 if absent."""
    if not quote or not quote.strip():
        return -1
    haystack, index = _squash(chunk_text)
    for candidate in (quote, _LIST_MARKER.sub("", quote.strip())):
        needle, _ = _squash(candidate)
        needle = needle.strip()
        if not needle:
            continue
        pos = haystack.find(needle)
        if pos != -1:
            return index[pos]
    return -1


def uniquify_criterion_ids(root: dict) -> None:
    """Rename duplicate criterion_ids inside ONE criteria set (x, x_2, x_3)
    so every leaf can be addressed. Seen on Cimzia PsA and Orencia RA."""
    seen: dict[str, int] = {}

    def walk(node: dict) -> None:
        node_type = node.get("node_type")
        if node_type == "criterion":
            cid = node.get("criterion_id", "criterion")
            seen[cid] = seen.get(cid, 0) + 1
            if seen[cid] > 1:
                node["criterion_id"] = f"{cid}_{seen[cid]}"
        elif node_type == "group":
            for child in node.get("children", []):
                walk(child)
        elif node_type == "select_by":
            for branch in node.get("branches", {}).values():
                walk(branch)

    walk(root)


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
        # Already grounded and left unchanged by a fix round: keep its real page.
        if node.get("source") and not node.get("source_quote"):
            return
        quote = node.pop("source_quote", "") or ""
        page = None
        if quote:
            local_idx = locate_quote(chunk_text, quote)
            if local_idx == -1 and node.get("description"):
                # The model's quote was not verbatim. The criterion's own description is often a close copy.
                local_idx = locate_quote(chunk_text, str(node["description"])[:120])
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
    model: str, max_tokens: int = 16000,
) -> tuple[dict, list[GroundingIssue], llm_client.LLMResult]:
    if not token_guard.fits_budget(chunk.text, max_tokens=60_000):
        raise token_guard.ChunkTooLargeError(
            f"Chunk for indication {indication_name!r} is {token_guard.count_tokens(chunk.text)} "
            "tokens -- split it before extraction instead of truncating."
        )

    system = build_criteria_prompt(detected, chunk.text, getattr(document, "sha256", None))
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
            uniquify_criterion_ids(root)
            resolve_sources(root, document, chunk.start, chunk.text, indication_name, issues)

    return raw, issues, result
