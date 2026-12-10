"""Deterministic validators that check a parsed record against the rules a
payer profile already states explicitly -- turning several of the STEP 0
discrepancy-report findings (empty codes that shouldn't be, "proven" tier
on a single-tier payer, plan_year coerced to 12 months) into automatic
rejects instead of silent pass-throughs.

These run on the *parsed* pydantic objects (pipeline.schema), not raw
dicts, so a structurally-broken record never reaches this stage at all --
pydantic itself already rejected it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pipeline.payer_profile import DetectedTemplate
from pipeline.schema import (
    CriteriaSet, CriterionNode, GroupNode, Indication, iter_criterion_nodes, iter_group_nodes,
)


@dataclass
class ValidationIssue:
    severity: str  # "error" or "warning"
    path: str
    message: str
    code: str = ""  # machine-readable kind, e.g. "one_of_flattened"; used to decide on a structure repair


def validate_criteria_set(indication: Indication, cs: CriteriaSet, template: dict) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    path = f"indications[{indication.indication_id}].criteria_sets"

    tier_vocab = template.get("tier_vocabulary", [])
    if not tier_vocab:
        if cs.tier != "medically_necessary":
            issues.append(ValidationIssue(
                "error", path,
                f"tier={cs.tier!r} but this payer/template has no tier distinction "
                f"(tier_vocabulary is empty) -- expected 'medically_necessary'.",
            ))
    elif cs.tier not in tier_vocab:
        issues.append(ValidationIssue(
            "error", path,
            f"tier={cs.tier!r} is not in this template's tier_vocabulary {tier_vocab}.",
        ))

    phase_vocab = template.get("phase_vocabulary", [])
    if not phase_vocab:
        if cs.therapy_phase is not None:
            issues.append(ValidationIssue(
                "error", path,
                f"therapy_phase={cs.therapy_phase!r} but this template has no phase "
                f"distinction (phase_vocabulary is empty) -- expected None.",
            ))
    elif cs.therapy_phase not in phase_vocab:
        issues.append(ValidationIssue(
            "error", path,
            f"therapy_phase={cs.therapy_phase!r} is not in this template's phase_vocabulary {phase_vocab}.",
        ))

    duration_convention = template.get("duration_convention")
    if duration_convention == "plan_year" and cs.auth_duration_unit == "plan_year":
        if cs.auth_duration_months is not None:
            issues.append(ValidationIssue(
                "error", path,
                f"auth_duration_unit='plan_year' but auth_duration_months="
                f"{cs.auth_duration_months} is set -- plan_year must leave months null, "
                "never guess 12.",
            ))
    elif duration_convention == "dose_count" and cs.auth_duration_unit == "dose_count":
        if cs.auth_duration_doses is None:
            issues.append(ValidationIssue(
                "warning", path,
                "auth_duration_unit='dose_count' but auth_duration_doses is not set.",
            ))

    return issues


def validate_indication_codes(indication: Indication, template: dict) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    path = f"indications[{indication.indication_id}]"

    codes_present = template.get("codes_present", {})
    if codes_present.get("icd10") is False and indication.icd10_codes:
        codes = [c.code for c in indication.icd10_codes]
        issues.append(ValidationIssue(
            "error", path,
            f"icd10_codes={codes} but this template's codes_present.icd10 "
            "is false -- this payer/template never states ICD-10 codes, so these are "
            "almost certainly hallucinated. Reject and re-check the source.",
        ))

    return issues


def validate_record_codes(hcpcs_codes: list[str], template: dict) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    codes_present = template.get("codes_present", {})
    if codes_present.get("hcpcs") is False and hcpcs_codes:
        issues.append(ValidationIssue(
            "error", "service.hcpcs_codes",
            f"hcpcs_codes={hcpcs_codes} but this template's codes_present.hcpcs is false -- "
            "this payer/template never states HCPCS codes inline. Reject and re-check the source.",
        ))
    return issues


def validate_indication(indication: Indication, detected: DetectedTemplate) -> list[ValidationIssue]:
    template = detected.template
    issues = list(validate_indication_codes(indication, template))
    for cs in indication.criteria_sets:
        issues.extend(validate_criteria_set(indication, cs, template))
    return issues


def has_errors(issues: list[ValidationIssue]) -> bool:
    return any(i.severity == "error" for i in issues)



# --- structure checks against the SOURCE TEXT -------------------------------
# These are the failures seen in the five Blue Shield records reviewed on
# 2026-12-09: "ONE of the following" lists written as required (ALL) criteria,
# weight bands written as sibling criteria a patient can never all satisfy,
# empty criteria sets, and a reauthorization block silently missing. All are
# detectable without an LLM, so they cost nothing and run on every record.

_ONE_OF = re.compile(
    r"\b(?:any\s+)?one\s+of\s+the\s+following|\bat\s+least\s+one\s+of\s+the\s+following", re.IGNORECASE
)
_BAND = re.compile(r"(\d+\s*(?:kg|lbs?|years?|yrs?|mg/m2)\b|[<>\u2264\u2265]\s*\d+)", re.IGNORECASE)

STRUCTURE_ERROR_CODES = {"one_of_flattened", "banded_dosing_siblings", "empty_group", "missing_phase"}


def _is_banded(c: CriterionNode) -> bool:
    # The band can sit in the description ("< 75 kg 10 mg/kg") or in parameters
    # ({"weight_range": "10 kg to less than 20 kg"}); check both.
    text = c.description + " " + json.dumps(c.parameters, default=str)
    return bool(_BAND.search(text)) and bool(re.search(r"\bkg\b|\byears?\b|m2|weight", text, re.IGNORECASE))


def validate_structure(indication: Indication, slice_text: str, template: dict) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    path = f"indications[{indication.indication_id}]"

    # 1. every "ONE of the following" in the source needs an ANY group in the tree
    n_one_of = len(_ONE_OF.findall(slice_text))
    n_any = sum(
        1 for cs in indication.criteria_sets for g in iter_group_nodes(cs.root) if g.operator == "ANY"
    )
    if n_one_of > n_any:
        issues.append(ValidationIssue(
            "error", path,
            f"source text has {n_one_of} 'ONE of the following' list(s) but the tree has only {n_any} ANY group(s): "
            "alternatives were probably flattened into required (ALL) criteria.",
            code="one_of_flattened",
        ))

    for i, cs in enumerate(indication.criteria_sets):
        cs_path = f"{path}.criteria_sets[{i}]({cs.therapy_phase})"

        # 2. empty groups / empty criteria sets
        for g in iter_group_nodes(cs.root):
            if not g.children:
                issues.append(ValidationIssue(
                    "error", cs_path,
                    f"group {g.label!r} has no children (empty criteria set or placeholder group).",
                    code="empty_group",
                ))

        # 3. banded dosing written as sibling criteria inside one ALL group
        for g in iter_group_nodes(cs.root):
            if g.operator != "ALL":
                continue
            banded = [
                c for c in g.children
                if isinstance(c, CriterionNode) and c.criterion_type == "dosing_per_fda_label"
                and _is_banded(c)
            ]
            if len(banded) >= 2:
                issues.append(ValidationIssue(
                    "error", cs_path,
                    f"{len(banded)} weight/age-banded dosing criteria are siblings in an ALL group "
                    f"({[c.criterion_id for c in banded]}). A patient falls in one band only: use one dosing "
                    "criterion with parameters.bands.",
                    code="banded_dosing_siblings",
                ))

        # 4. duplicate ids inside one set
        ids = [c.criterion_id for c in iter_criterion_nodes(cs.root)]
        dupes = sorted({x for x in ids if ids.count(x) > 1})
        if dupes:
            issues.append(ValidationIssue("warning", cs_path, f"duplicate criterion_id(s): {dupes}", code="duplicate_id"))

    # 5. a phase the source describes but the record lacks (profile-driven keywords)
    keywords = template.get("phase_detection", {}).get("keywords", {})
    have = {cs.therapy_phase for cs in indication.criteria_sets}
    for phase, words in keywords.items():
        if phase in have:
            continue
        for word in words:
            if re.search(r"(?im)^[ \t]*" + re.escape(word) + r"\b", slice_text):
                issues.append(ValidationIssue(
                    "error", path,
                    f"source text has a '{word}' block but no criteria_set with therapy_phase={phase!r}.",
                    code="missing_phase",
                ))
                break

    return issues


def structure_errors(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    return [i for i in issues if i.severity == "error" and i.code in STRUCTURE_ERROR_CODES]


# --- indication coverage vs the policy's own condition list ------------------

def _tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", name.lower()))


def _same_condition(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    if ta <= tb or tb <= ta:
        return True
    return len(ta & tb) / len(ta | tb) >= 0.5


def check_indication_coverage(discovered_names: list[str], listed_conditions: list[str]) -> list[str]:
    """Compare what discovery found against the condition list the policy
    itself prints. Free, deterministic, and catches both a dropped indication
    and an invented one."""
    messages = []
    for listed in listed_conditions:
        if not any(_same_condition(listed, d) for d in discovered_names):
            messages.append(f"policy lists condition {listed!r} but no indication was discovered for it")
    for found in discovered_names:
        if listed_conditions and not any(_same_condition(found, l) for l in listed_conditions):
            messages.append(f"discovered indication {found!r} is not in the policy's own condition list")
    return messages
