"""Per-document orchestration: discover indications, slice the shared
coverage-criteria chunk into per-indication text, extract each one, then
run the completeness check-and-repair loop CLAUDE.md asks for (deterministic
ledger first, LLM gap-checker second, bounded repair last -- max 1 round
for now, never free-roaming).
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pipeline import agent, chunker, extract, field_extractors, ingest, llm_client, normalize, payer_profile, validators
from pipeline.payer_profile import DetectedTemplate
from pipeline.schema import Indication

GAP_CHECK_SYSTEM = """You are a careful second reviewer, not the original extractor. You are \
given one indication's full source text and a list of EXTRACTED criteria already pulled from it. \
Find any coverage REQUIREMENT (something a patient/chart must satisfy) stated in the text that is \
NOT represented by any extracted criterion. Do not flag text that is just connective language \
("-AND-", numbering, headers), or already covered by an extracted criterion in different words.

Two fields are handled by a separate deterministic step -- never flag these:
- the AUTHORIZATION DURATION itself (e.g. "Coverage Period: one year", "Approval Duration: ...").
- the ICD-10 CODE LIST (a line literally starting "ICD-10:").
Everything else under a "Covered Doses:"/"Covered Dose:" label IS your concern: if it states an \
actual dose amount, frequency, or maximum (e.g. "Not to exceed 2 mg/kg every 8 weeks"), and no \
extracted criterion captures that dosing limit, FLAG IT -- that is a real dosing_per_fda_label \
requirement, not just a duration number.

ALSO report, in the same list, any place where an extracted criterion is WEAKER or DIFFERENT from the text:
- an alternative the text allows was left out (e.g. "or contraindication to ...", "or intolerable side effect", \
"or a medical reason why ... cannot be used");
- two options that the text joins with "or" were split so that a patient who needs only ONE of them would fail;
- a numeric limit, duration, age, lab value or timeframe was changed or dropped.
For these, quote the source phrase and say in why_missing what the extracted criterion got wrong.

Return ONLY this JSON object, no prose:
{"missing_requirements": [{"quote": "verbatim text of the missed requirement, 3-20 words", \
"why_missing": "one sentence"}]}
If nothing is missing, return {"missing_requirements": []}."""

SCHEMA_REPAIR_SUFFIX = """

Your previous JSON output failed validation with these errors:
{errors}

Return the full corrected JSON object. Fix ONLY what the errors above point at (e.g. replace an \
invalid criterion_type with the closest valid one from the enum above, or "other" if none fit) -- \
do not otherwise change anything that was not flagged as an error."""

REPAIR_SYSTEM_SUFFIX = """

A second reviewer found that your previous extraction MISSED the following requirements from the \
source text. Re-extract the full criteria_sets array, keeping everything you already had correct, \
and ADD each missed requirement as a new criterion inside the children of the EXISTING group for \
the matching tier/phase. Only create a whole new criteria_sets entry if an entire tier/phase block \
(e.g. a reauthorization block) is completely absent from your previous output -- a single missed \
dosing or duration detail is NEVER a reason to create a new criteria_sets entry; it belongs inside \
the criteria_set that already exists for that phase. Do not remove anything you already had right, \
and do not duplicate a criteria_set that already exists for the same tier/phase.

Missed requirements:
{missed_list}"""

STRUCTURE_REPAIR_SUFFIX = """

A deterministic check found STRUCTURAL problems in your previous output:
{issues}

Return the full corrected JSON object. Fix ONLY these problems: put "ONE of the following" alternatives into \
ANY groups, merge weight/age-banded dosing into ONE criterion with parameters.bands, remove empty groups and \
empty criteria_sets, and add a criteria_set for any initial/continuation block the text has but your output \
lacks. Keep every criterion that was already correct, with the same wording.

Your previous criteria_sets:
{previous}"""

_DURATION_FIELDS = ("auth_duration_months", "auth_duration_unit", "auth_duration_weeks", "auth_duration_doses")


@dataclass
class IndicationSlice:
    start: int
    text: str
    doc_sha: str | None = None  # sha256 of the PDF; lets example selection skip a sample built from this same PDF
    bounded: bool = True  # False if we couldn't locate this indication's own
    # boundaries and fell back to the whole shared chunk -- deterministic
    # field-fills that assume "this text belongs to this indication" must
    # skip an unbounded slice, or they'll attribute another indication's
    # content (e.g. its ICD-10 codes) to this one.


@dataclass
class IndicationResult:
    indication_id: str
    indication_name: str
    raw: dict
    grounding_issues: list
    profile_issues: list
    gap_check_findings: list = field(default_factory=list)
    repaired: bool = False
    auto_filled: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    agent_unresolved: list = field(default_factory=list)


@dataclass
class DocumentResult:
    pdf_path: str
    template_id: str
    line_of_business: str | None
    indications: list[IndicationResult]
    total_prompt_tokens: int
    total_completion_tokens: int
    document_issues: list[str] = field(default_factory=list)  # e.g. a condition the policy lists but discovery missed


def _locate_unique(chunk_text: str, needle: str) -> int:
    """Find needle's offset, but ONLY if it occurs exactly once in the
    chunk. A needle that recurs (e.g. a boilerplate phrase repeated before
    every indication, like "Meets medical necessity if all the following
    are met") is not a real boundary marker -- trusting find()'s first hit
    for a non-unique quote is exactly what let one indication's slice
    swallow a different, earlier indication's entire section in testing."""
    if not needle or not needle.strip():
        return -1
    needle = needle.strip()
    # 1. the needle alone on its line is a real heading, even when the same
    #    words also occur inside criteria text elsewhere in the chunk.
    for pattern in (r"(?m)^[ \t]*" + re.escape(needle) + r"[ \t]*$", r"(?m)^[ \t]*" + re.escape(needle)):
        hits = [m.start() for m in re.finditer(pattern, chunk_text)]
        if len(hits) == 1:
            return hits[0]
    # 2. otherwise only a substring that occurs exactly once.
    if chunk_text.count(needle) != 1:
        return -1
    return chunk_text.find(needle)


def slice_by_indications(chunk, discovered: list[extract.DiscoveredIndication]) -> dict[str, IndicationSlice]:
    """Locate each discovered indication's own text inside the chunk and
    slice the chunk into per-indication text, from one indication's start
    to the next (or end of chunk).

    Tries the heading_quote first, then the bare indication_name as a second
    attempt (the model's own discovered quote can fail to match verbatim
    even when the indication name itself, e.g. a disease heading, does).
    Both attempts require the needle to be unique in the chunk (see
    _locate_unique) -- a non-unique match is worse than no match, since it
    silently anchors this indication's slice to the wrong location. An
    indication neither locates falls back to the whole shared chunk, but
    with bounded=False -- callers must not treat an unbounded slice as if
    its content exclusively belongs to that indication (see
    fill_deterministic_fields)."""
    located = []
    unlocated = []
    for d in discovered:
        idx = _locate_unique(chunk.text, d.heading_quote)
        if idx == -1:
            idx = _locate_unique(chunk.text, d.indication_name)
        if idx == -1:
            unlocated.append(d)
        else:
            located.append((idx, d))

    located.sort(key=lambda pair: pair[0])
    slices: dict[str, IndicationSlice] = {}
    for i, (idx, d) in enumerate(located):
        end = located[i + 1][0] if i + 1 < len(located) else len(chunk.text)
        slices[d.indication_id] = IndicationSlice(start=chunk.start + idx, text=chunk.text[idx:end], bounded=True)

    for d in unlocated:
        slices[d.indication_id] = IndicationSlice(start=chunk.start, text=chunk.text, bounded=False)

    return slices


def run_gap_check(indication_slice: IndicationSlice, raw: dict, model: str) -> tuple[list[dict], llm_client.LLMResult]:
    import json
    user = (
        f"Source text:\n{indication_slice.text}\n\n"
        f"Extracted criteria_sets (JSON):\n{json.dumps(raw.get('criteria_sets', []))}"
    )
    result_json, result = llm_client.call_json(GAP_CHECK_SYSTEM, user, model=model, max_tokens=8192,
                                                  context="gap_check")
    return result_json.get("missing_requirements", []), result


def run_repair(detected: DetectedTemplate, indication_name: str, indication_slice: IndicationSlice,
               missing: list[dict], model: str) -> tuple[dict, llm_client.LLMResult]:
    system = extract.build_criteria_prompt(detected, indication_slice.text, indication_slice.doc_sha) + REPAIR_SYSTEM_SUFFIX.format(
        missed_list="\n".join(f"- {m['quote']} ({m.get('why_missing', '')})" for m in missing)
    )
    user = f"Indication: {indication_name}\n\nSource text:\n{indication_slice.text}"
    raw, result = llm_client.call_json(system, user, model=model, max_tokens=16000, context="repair")
    return raw, result


def run_structure_repair(detected: DetectedTemplate, indication_name: str, indication_slice: IndicationSlice,
                          raw: dict, issues: list, model: str) -> tuple[dict, llm_client.LLMResult]:
    system = extract.build_criteria_prompt(detected, indication_slice.text, indication_slice.doc_sha) + STRUCTURE_REPAIR_SUFFIX.format(
        issues="\n".join(f"- {i.message}" for i in issues),
        previous=json.dumps(raw.get("criteria_sets", [])),
    )
    user = f"Indication: {indication_name}\n\nSource text:\n{indication_slice.text}"
    return llm_client.call_json(system, user, model=model, max_tokens=16000, context="structure_repair")


def _ground_all(raw: dict, doc, indication_slice: IndicationSlice, indication_name: str) -> list:
    """Make criterion ids unique and resolve every source_quote to a real page
    for every criteria_set of a (re-)generated raw dict."""
    issues: list = []
    for cs in raw.get("criteria_sets", []):
        root = cs.get("root")
        if root:
            extract.uniquify_criterion_ids(root)
            extract.resolve_sources(root, doc, indication_slice.start, indication_slice.text, indication_name, issues)
    return issues


def _duration_for_set(entries: list[dict], cs: dict, index: int, n_sets: int) -> dict | None:
    """Pick the grounded duration for one criteria_set, by phase label, never
    by blind position. Returns None when the text does not settle it."""
    if not entries:
        return None
    phase = cs.get("therapy_phase")
    by_phase: dict = {}
    for e in entries:
        if e["phase"]:
            by_phase.setdefault(e["phase"], e["duration"])  # FIRST occurrence: later ones may belong to a neighbouring indication
    if phase in by_phase:
        return by_phase[phase]
    if len(entries) == 1 and entries[0]["phase"] is None:
        return entries[0]["duration"]  # one value stated for the whole indication
    if not by_phase and n_sets > 1 and len(entries) == n_sets:
        # one unlabeled/non-phase value per set, in order: "Prophylaxis ...: 1 month /
        # Treatment ...: Yearly", or one Coverage Period block per phase.
        return entries[index]["duration"]
    return None


def fill_deterministic_fields(indication_slice: IndicationSlice, raw: dict, template: dict) -> list[str]:
    """Fill/override icd10_codes and criteria_set durations from regex-parsed
    labels in the source text, instead of leaving it to an LLM gap-check-and-
    repair round -- or, worse, trusting a value the model guessed itself.

    Only runs on a bounded slice (see slice_by_indications): an unbounded
    slice is the whole shared chunk, so an "ICD-10:" label found in it could
    belong to a different indication entirely -- attributing it here is
    exactly the cross-indication misattribution bug this guard prevents."""
    # Housekeeping that needs no slice: parameter key names, drug-name typos, criticality.
    filled = normalize.normalize_raw(raw)

    if not indication_slice.bounded:
        return filled

    codes = field_extractors.extract_icd10_codes(indication_slice.text)
    if codes and codes != raw.get("icd10_codes"):
        old = raw.get("icd10_codes")
        raw["icd10_codes"] = codes
        filled.append(f"icd10_codes: grounded regex extraction {codes} overrode model output {old!r}")
    elif not codes and raw.get("icd10_codes") and template.get("codes_present", {}).get("icd10"):
        # This indication's own bounded slice has NO "ICD-10:" label at all,
        # yet the model filled icd10_codes anyway -- with no in-slice label
        # to ground it, that's not paraphrasing, it's invention (seen in
        # testing: a plausible-looking but nowhere-stated code). Blank it
        # rather than keep an ungrounded guess.
        old = raw.get("icd10_codes")
        raw["icd10_codes"] = []
        filled.append(f"icd10_codes: cleared ungrounded model output {old!r} (no ICD-10 label in this indication's text)")

    entries = field_extractors.find_phase_durations(indication_slice.text)
    sets = raw.get("criteria_sets", [])
    legacy = None
    duration_convention = template.get("duration_convention")
    for i, cs in enumerate(sets):
        # Grounded text beats the model: when the slice states a duration for
        # this phase, use it even if the model already put something there
        # (it wrote "1 month" for a "one year" reauthorization on Tezspire).
        target = _duration_for_set(entries, cs, i, len(sets))
        if target is None and not field_extractors.has_period_label(indication_slice.text):
            # Legacy positional fallback, ONLY for documents that have no Coverage Period /
            # Approval Duration label at all. A label that is present but ambiguous is left
            # for review instead of being guessed.
            wrong_plan_year = duration_convention != "plan_year" and cs.get("auth_duration_unit") == "plan_year"
            if field_extractors.needs_duration_fill(cs) or wrong_plan_year:
                if legacy is None:
                    legacy = field_extractors.find_all_durations(indication_slice.text)
                if i < len(legacy):
                    target = legacy[i]
        if target is None:
            continue
        new = {k: None for k in _DURATION_FIELDS}
        new.update(target)
        old = {k: cs.get(k) for k in _DURATION_FIELDS}
        if all(old.get(k) == new[k] for k in _DURATION_FIELDS):
            continue
        # Clear every duration field first, not just the ones the new value
        # sets, so no stale months sits next to a freshly set weeks.
        cs.update(new)
        filled.append(f"criteria_sets[{i}] duration={target} (was {old})")

    return filled


def repair_schema_errors(detected: DetectedTemplate, indication_name: str, indication_slice: IndicationSlice,
                          raw: dict, errors: str, model: str) -> tuple[dict, llm_client.LLMResult]:
    system = extract.build_criteria_prompt(detected, indication_slice.text, indication_slice.doc_sha) + SCHEMA_REPAIR_SUFFIX.format(errors=errors)
    user = (
        f"Indication: {indication_name}\n\nSource text:\n{indication_slice.text}\n\n"
        f"Your previous output:\n{raw}"
    )
    return llm_client.call_json(system, user, model=model, max_tokens=16000, context="schema_repair")


def validate_with_schema_repair(doc, detected: DetectedTemplate, indication_name: str,
                                 indication_slice: IndicationSlice, indication_id: str, raw: dict,
                                 model: str) -> tuple[Indication | None, dict, list, list | None, int, int]:
    """Try to parse+validate raw into an Indication. On a pydantic failure,
    do ONE repair round feeding the exact errors back to the model, per
    CLAUDE.md's bounded check-and-repair loop (max rounds, never free-roaming).

    Returns (indication, raw, profile_issues, fresh_grounding_issues, prompt_tokens,
    completion_tokens). fresh_grounding_issues is None when no repair ran (the
    caller's existing grounding_issues are still valid); it is a real list,
    possibly empty, whenever repair produced new criteria whose source_quote
    fields need resolving -- resolve_sources must never be re-run on already-
    resolved criteria, since it would wrongly treat their resolved "source"
    as a missing quote."""
    prompt_tokens = completion_tokens = 0
    try:
        indication = Indication(indication_id=indication_id, **raw)
        return indication, raw, [], None, prompt_tokens, completion_tokens
    except Exception as e:
        raw, result = repair_schema_errors(detected, indication_name, indication_slice, raw, str(e), model)
        prompt_tokens += result.prompt_tokens
        completion_tokens += result.completion_tokens

        fresh_grounding_issues = _ground_all(raw, doc, indication_slice, indication_name)

        try:
            indication = Indication(indication_id=indication_id, **raw)
            return indication, raw, [], fresh_grounding_issues, prompt_tokens, completion_tokens
        except Exception as e2:
            return (None, raw, [f"SCHEMA VALIDATION FAILED after repair attempt: {e2}"],
                    fresh_grounding_issues, prompt_tokens, completion_tokens)


def refine_indication(doc, detected: DetectedTemplate, d: "extract.DiscoveredIndication",
                      indication_slice: IndicationSlice, raw: dict, model: str, max_fix_rounds: int,
                      budget: "agent.Budget | None") -> tuple[dict, list | None, list, list, int, int]:
    """The verify-and-fix loop for one indication (see pipeline/agent.py).

    Returns (raw, grounding_issues_or_None, notes, unresolved, prompt_tokens, completion_tokens).
    grounding_issues is None when nothing was changed (the caller's existing ones stay valid)."""
    notes: list[str] = []
    ptok = ctok = 0
    system_base = extract.build_criteria_prompt(detected, indication_slice.text, indication_slice.doc_sha)
    current, prev, prev_defects, prev_grounding = raw, None, None, None
    grounding_out = None
    defects: list = []

    for attempt in range(max_fix_rounds + 1):
        if budget is not None and budget.exceeded():
            notes.append("agent stopped: budget reached")
            break
        hints = agent.audit(indication_slice.text, current)
        defects, vres = agent.verify(indication_slice.text, current, hints, model, d.indication_name)
        ptok += vres.prompt_tokens
        ctok += vres.completion_tokens
        if budget is not None:
            budget.add(vres.prompt_tokens, vres.completion_tokens)

        if prev is not None and len(defects) > len(prev_defects):
            notes.append(f"agent fix reverted: the auditor found more defects after it ({len(defects)} > {len(prev_defects)})")
            current, defects, grounding_out = prev, prev_defects, prev_grounding
            break
        if not defects or attempt == max_fix_rounds:
            break

        system, user = agent.build_fix_call(system_base, d.indication_name, indication_slice.text, current, defects)
        candidate, fres = llm_client.call_json(system, user, model=model, max_tokens=16000, context="agent_fix")
        ptok += fres.prompt_tokens
        ctok += fres.completion_tokens
        if budget is not None:
            budget.add(fres.prompt_tokens, fres.completion_tokens)
        if not isinstance(candidate, dict) or not candidate.get("criteria_sets"):
            notes.append("agent fix rejected: no criteria_sets returned")
            break

        agent.restore_sources(current, candidate)
        safe, why = agent.fix_is_safe(current, candidate)
        if not safe:
            notes.append(f"agent fix rejected: {why}")
            break
        cand_grounding = _ground_all(candidate, doc, indication_slice, d.indication_name)
        fill_deterministic_fields(indication_slice, candidate, detected.template)
        try:
            Indication(indication_id=d.indication_id, **candidate)
        except Exception as e:
            notes.append(f"agent fix rejected: invalid structure ({str(e)[:120]})")
            break

        notes.append(f"agent fix round {attempt + 1} applied for {len(defects)} defect(s): "
                     + "; ".join(x.short() for x in defects))
        prev, prev_defects, prev_grounding = current, defects, grounding_out
        current, grounding_out = candidate, cand_grounding

    unresolved = [x.short() for x in defects]
    return current, grounding_out, notes, unresolved, ptok, ctok


def process_indication(doc, detected: DetectedTemplate, d: "extract.DiscoveredIndication",
                        indication_slice: IndicationSlice, model: str,
                        gap_check: bool, agent_rounds: int = 0,
                        budget: "agent.Budget | None" = None) -> tuple[IndicationResult, int, int]:
    """Full extract -> deterministic-fill -> gap-check -> repair -> schema-
    repair pipeline for ONE indication. Pulled out of extract_document so it
    can be run concurrently across indications (and documents) -- each call
    only reads shared, already-computed inputs (doc, detected, indication_slice)
    and returns its own result, so there is no shared mutable state between
    concurrent calls."""
    total_prompt_tokens = 0
    total_completion_tokens = 0

    raw, grounding_issues, result = extract.extract_criteria_for_indication(
        doc, indication_slice, detected, d.indication_name, model=model,
    )
    total_prompt_tokens += result.prompt_tokens
    total_completion_tokens += result.completion_tokens

    auto_filled = fill_deterministic_fields(indication_slice, raw, detected.template)

    gap_findings: list[dict] = []
    repaired = False

    if gap_check and agent_rounds == 0:
        # Always ask the gap-checker, rather than gating on the
        # coverage ledger's claim-matching: that match is only an
        # approximate re-search on each criterion's description
        # prefix, and a handful of short/generic descriptions can
        # accidentally "claim" enough of the slice to suppress the
        # gap-check entirely even when real criteria are missing
        # (this is exactly what let Severe Asthma/Blue Shield through
        # with 3 of 4 real criteria absent and no gap-check firing).
        gap_findings, gap_result = run_gap_check(indication_slice, raw, model=model)
        total_prompt_tokens += gap_result.prompt_tokens
        total_completion_tokens += gap_result.completion_tokens

        if gap_findings:
                raw_before, grounding_before = raw, grounding_issues
                raw_after, repair_result = run_repair(detected, d.indication_name, indication_slice,
                                                        gap_findings, model=model)
                total_prompt_tokens += repair_result.prompt_tokens
                total_completion_tokens += repair_result.completion_tokens

                # A repair re-writes the whole tree, so it can also lose things. Accept it only if it
                # did not shrink the criteria list; otherwise keep the first draft and say so.
                if normalize.count_criteria(raw_after) >= normalize.count_criteria(raw_before):
                    raw = raw_after
                    repaired = True
                    grounding_issues = _ground_all(raw, doc, indication_slice, d.indication_name)
                    auto_filled += fill_deterministic_fields(indication_slice, raw, detected.template)
                else:
                    raw, grounding_issues = raw_before, grounding_before
                    auto_filled.append(
                        "gap repair rejected: it returned fewer criteria than the first draft "
                        f"({normalize.count_criteria(raw_after)} < {normalize.count_criteria(raw_before)}); "
                        "findings kept for review: " + "; ".join(g.get("quote", "") for g in gap_findings))

    indication, raw, profile_issues, fresh_grounding_issues, repair_prompt_tokens, repair_completion_tokens = (
        validate_with_schema_repair(doc, detected, d.indication_name, indication_slice, d.indication_id, raw, model)
    )
    total_prompt_tokens += repair_prompt_tokens
    total_completion_tokens += repair_completion_tokens
    if fresh_grounding_issues is not None:
        grounding_issues = fresh_grounding_issues
        auto_filled += fill_deterministic_fields(indication_slice, raw, detected.template)
    if indication is not None:
        profile_issues = validators.validate_indication(indication, detected)
        structure_issues = validators.validate_structure(indication, indication_slice.text, detected.template)
        profile_issues = profile_issues + structure_issues

        # One bounded structure-repair round, only when the free deterministic
        # checks found a structural defect, and only accepted if it strictly
        # reduces the number of structural errors (never trades one for another).
        errors = validators.structure_errors(structure_issues)
        if errors and gap_check:
            raw2, struct_result = run_structure_repair(detected, d.indication_name, indication_slice,
                                                         raw, errors, model=model)
            total_prompt_tokens += struct_result.prompt_tokens
            total_completion_tokens += struct_result.completion_tokens
            grounding2 = _ground_all(raw2, doc, indication_slice, d.indication_name)
            filled2 = fill_deterministic_fields(indication_slice, raw2, detected.template)
            try:
                indication2 = Indication(indication_id=d.indication_id, **raw2)
            except Exception:
                indication2 = None
            if indication2 is not None:
                issues2 = (validators.validate_indication(indication2, detected)
                           + validators.validate_structure(indication2, indication_slice.text, detected.template))
                if len(validators.structure_errors(issues2)) < len(errors):
                    raw, grounding_issues, profile_issues = raw2, grounding2, issues2
                    auto_filled += ["structure repair applied: " + "; ".join(e.message for e in errors)] + filled2
                    repaired = True

    agent_unresolved: list = []
    if gap_check and agent_rounds > 0 and indication is not None:
        raw, new_grounding, agent_notes, agent_unresolved, a_ptok, a_ctok = refine_indication(
            doc, detected, d, indication_slice, raw, model, agent_rounds, budget)
        total_prompt_tokens += a_ptok
        total_completion_tokens += a_ctok
        auto_filled += agent_notes
        if new_grounding is not None:
            grounding_issues = new_grounding
            repaired = True
            indication = Indication(indication_id=d.indication_id, **raw)
            profile_issues = (validators.validate_indication(indication, detected)
                              + validators.validate_structure(indication, indication_slice.text, detected.template))

    ind_result = IndicationResult(
        indication_id=d.indication_id, indication_name=d.indication_name, raw=raw,
        grounding_issues=grounding_issues, profile_issues=profile_issues,
        gap_check_findings=gap_findings, repaired=repaired, auto_filled=auto_filled,
        prompt_tokens=total_prompt_tokens, completion_tokens=total_completion_tokens,
        agent_unresolved=agent_unresolved,
    )
    return ind_result, total_prompt_tokens, total_completion_tokens


# One worker per indication, up to this many. With the old fixed 4, a policy with 6 indications (UHC Cimzia) ran
# them in two waves, so the document took about twice as long as its slowest indication. The number of requests
# actually in flight is still capped inside llm_client (LLM_MAX_IN_FLIGHT).
MAX_INDICATION_WORKERS = int(os.environ.get("INDICATION_WORKERS", "8"))


def extract_document(pdf_path: str, payer_id: str, model: str, gap_check: bool = True,
                      max_workers: int | None = None, agent_rounds: int = 2,
                      budget: "agent.Budget | None" = None) -> DocumentResult:
    doc = ingest.extract_pages(pdf_path)
    profile = payer_profile.load_profile(payer_id)
    detected = payer_profile.detect_template(profile, doc.full_text)

    chunks = chunker.chunk_by_headings(doc, detected.template["section_map"])
    kept = chunker.kept_chunks(chunks)
    # Where the criteria are is set per template in the payer profile:
    #   "criteria_span":   one run of small per-indication blocks, joined into one chunk (Humana)
    #   "criteria_labels": section label(s) that hold the criteria (Cigna: coverage_policy); default coverage_criteria
    span_cfg = detected.template.get("criteria_span")
    if span_cfg:
        span = chunker.build_criteria_span(doc, span_cfg)
        coverage_chunks = [span] if span else []
        where = f"criteria_span markers {span_cfg['block_start_marker']!r} ... {span_cfg['block_end_marker']!r}"
    else:
        criteria_labels = detected.template.get("criteria_labels") or ["coverage_criteria"]
        # Skip heading-only stubs (Cigna has a 19-character "Coverage Policy" chunk before the real one): nothing to
        # extract from them, and each chunk costs a model call. The 50-character floor is my choice, not from a file.
        coverage_chunks = [c for c in kept if c.label in criteria_labels
                           and len(c.text.replace(c.heading_text or "", "", 1).strip()) >= 50]
        where = f"criteria sections {criteria_labels}"
    if not coverage_chunks:
        raise ValueError(
            f"Template {detected.template_id} matched {pdf_path}, but its {where} were not found. "
            f"Sections found: {sorted({c.label for c in kept})}. Check the payer profile.")

    total_prompt_tokens = 0
    total_completion_tokens = 0
    indication_results: list[IndicationResult] = []
    document_issues: list[str] = []

    for coverage_chunk in coverage_chunks:
        discovered, disc_result = extract.discover_indications(coverage_chunk.text, model=model)
        total_prompt_tokens += disc_result.prompt_tokens
        total_completion_tokens += disc_result.completion_tokens

        conditions_cfg = detected.template.get("conditions_list")
        if conditions_cfg:
            listed = field_extractors.parse_listed_conditions(
                doc.full_text, conditions_cfg["start_marker"], conditions_cfg["end_marker"])
            document_issues += validators.check_indication_coverage([x.indication_name for x in discovered], listed)

        slices = slice_by_indications(coverage_chunk, discovered)
        for sl in slices.values():
            sl.doc_sha = doc.sha256

        # Each indication is processed independently (own LLM calls, own
        # slice of text, own result) -- these are I/O-bound API calls, so
        # running them concurrently cuts wall-clock time roughly in
        # proportion to max_workers without changing what gets extracted.
        workers = max_workers or max(1, min(len(discovered), MAX_INDICATION_WORKERS))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(process_indication, doc, detected, d, slices[d.indication_id], model, gap_check,
                            agent_rounds, budget)
                for d in discovered
            ]
            results_by_id = {d.indication_id: future.result() for d, future in zip(discovered, futures)}

        # Preserve discovery order in the output regardless of which thread
        # finished first.
        for d in discovered:
            ind_result, ind_prompt_tokens, ind_completion_tokens = results_by_id[d.indication_id]
            total_prompt_tokens += ind_prompt_tokens
            total_completion_tokens += ind_completion_tokens
            indication_results.append(ind_result)

    return DocumentResult(
        pdf_path=pdf_path, template_id=detected.template_id, line_of_business=detected.line_of_business,
        indications=indication_results, total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens, document_issues=document_issues,
    )
