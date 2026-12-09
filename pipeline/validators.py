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

from dataclasses import dataclass

from pipeline.payer_profile import DetectedTemplate
from pipeline.schema import CriteriaSet, Indication


@dataclass
class ValidationIssue:
    severity: str  # "error" or "warning"
    path: str
    message: str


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
