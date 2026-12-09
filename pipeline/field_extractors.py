"""Deterministic (no LLM) extraction for ICD-10 codes and auth durations.

Per the project's own design principle -- deterministic checks first (free),
LLM checker second, human reviewer last -- these two fields have predictable
enough wording ("ICD-10: ...", "Coverage Period: ...") that regex gets them
right, grounded and free, instead of burning an LLM gap-check-and-repair
round on something a cheap model kept failing to put in the right field.
"""
from __future__ import annotations

import re

_ICD10_LABEL = re.compile(r"ICD-?10:?\s*(.+?)(?:\n\s*\n|\Z)", re.IGNORECASE | re.DOTALL)
_ICD10_CODE = re.compile(
    r"[A-Z]\d{2}(?:\.[\dX]{1,4}[A-Z]?)?(?:-[A-Z]?\d{2}(?:\.[\dX]{1,4}[A-Z]?)?)?", re.IGNORECASE
)


def extract_icd10_codes(text: str) -> list[str]:
    """Find every "ICD-10: ..." labeled block (can wrap multiple lines,
    ending at the next blank line) and pull out the code tokens, including
    a trailing 7th-character encounter-type letter (A/D/S, e.g. T78.00XA)."""
    codes: list[str] = []
    for label_match in _ICD10_LABEL.finditer(text):
        segment = label_match.group(1)
        codes.extend(m.group(0).upper() for m in _ICD10_CODE.finditer(segment))
    # Preserve order, drop duplicates.
    seen = set()
    deduped = []
    for c in codes:
        if c not in seen:
            seen.add(c)
            deduped.append(c)
    return deduped



# "every N weeks"/"per N weeks" is a dosing CADENCE (how often a dose is
# given), not the authorization duration -- the negative lookbehind keeps a
# "Covered Doses:" label usable for the genuine cases where it also states
# the auth duration (e.g. Orencia's "Covered Doses: ...: 1 month") without
# misreading "every 4 weeks" dosing frequency as a 4-week authorization.
_NOT_CADENCE = r"(?<!every )(?<!per )"
_DURATION_PATTERNS = [
    (re.compile(_NOT_CADENCE + r"\b(\d+)\s*week", re.IGNORECASE), lambda n: {"auth_duration_unit": "weeks", "auth_duration_weeks": int(n)}),
    (re.compile(_NOT_CADENCE + r"\b(\d+)\s*month", re.IGNORECASE), lambda n: {"auth_duration_unit": "months", "auth_duration_months": int(n)}),
    (re.compile(_NOT_CADENCE + r"\b(\d+)\s*dose", re.IGNORECASE), lambda n: {"auth_duration_unit": "dose_count", "auth_duration_doses": int(n)}),
    (re.compile(r"\bone year\b", re.IGNORECASE), lambda n: {"auth_duration_unit": "months", "auth_duration_months": 12}),
    (re.compile(r"\byearly\b", re.IGNORECASE), lambda n: {"auth_duration_unit": "months", "auth_duration_months": 12}),
    (re.compile(r"\bplan year\b", re.IGNORECASE), lambda n: {"auth_duration_unit": "plan_year", "auth_duration_months": None}),
]


def parse_duration(text: str) -> dict | None:
    """Best-effort parse of a duration phrase near "Coverage Period"/
    "Covered Doses"/"Approval Duration". Returns None (never guesses) if
    nothing in the text matches a known pattern."""
    window_match = re.search(
        r"(Coverage Period|Covered Doses|Approval Duration)[:\s]*(.{0,80})", text, re.IGNORECASE
    )
    search_text = window_match.group(2) if window_match else text

    for pattern, build in _DURATION_PATTERNS:
        m = pattern.search(search_text)
        if m:
            group = m.group(1) if m.groups() else None
            return build(group)
    return None


_DURATION_LABEL = re.compile(r"(Coverage Period|Covered Doses|Approval Duration)[:\s]*(.{0,80})", re.IGNORECASE)


def find_all_durations(text: str) -> list[dict]:
    """Parse every duration-labeled occurrence in text order (a document
    with initial + continuation phases typically states one each) -- used
    to fill criteria_sets positionally when there's one label per phase."""
    found = []
    for label_match in _DURATION_LABEL.finditer(text):
        segment = label_match.group(2)
        for pattern, build in _DURATION_PATTERNS:
            m = pattern.search(segment)
            if m:
                group = m.group(1) if m.groups() else None
                found.append(build(group))
                break
    return found


def needs_icd10_fill(raw_indication: dict, slice_text: str) -> bool:
    return not raw_indication.get("icd10_codes") and bool(_ICD10_LABEL.search(slice_text))


def needs_duration_fill(criteria_set: dict) -> bool:
    return (
        criteria_set.get("auth_duration_months") is None
        and criteria_set.get("auth_duration_doses") is None
        and criteria_set.get("auth_duration_weeks") is None
        and criteria_set.get("auth_duration_unit") is None
    )
