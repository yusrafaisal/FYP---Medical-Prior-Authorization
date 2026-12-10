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
# Also guards ranges like "every 2 or 4 weeks" / "every 2 to 4 weeks", where the
# second number is still a dosing cadence (seen on Xolair: it was parsed as a
# 4-week authorization).
_NOT_CADENCE = r"(?<!every )(?<!per )(?<!\d or )(?<!\d to )(?<!\d and )"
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



# --- phase-aware duration parsing -------------------------------------------
# A "Coverage Period:" block often states ONE value per phase, e.g.
#   Coverage Period:
#   Initial: 24 weeks
#   Reauthorization: one year
# find_all_durations() above returns one value per LABEL, so the second phase
# was never filled (Tezspire reauthorization ended up as "1 month"). This
# parses the block by its sub-labels instead of by position.

_PERIOD_LABEL = re.compile(r"(Coverage Period|Approval Duration|Authorization Duration)\s*:", re.IGNORECASE)
_BLOCK_STOP = re.compile(r"ICD-?10|Covered Doses?\s*:|Coverage Criteria|Meets medical necessity", re.IGNORECASE)
_SUBLABEL = re.compile(
    r"(?im)^[ \t]*(Initial|Re-?authorization|Reauth|Continuation|Renewal|Prophylaxis[^:\n]{0,40}|Treatment[^:\n]{0,40})[ \t]*:[ \t]*"
)
_MAX_BLOCK_CHARS = 300


def _phase_of(label: str) -> str | None:
    key = label.strip().lower()
    if key == "initial":
        return "initial"
    if key.startswith(("re-auth", "reauth", "continuation", "renewal")):
        return "continuation"
    return None


def _parse_duration_value(value: str) -> dict | None:
    """The duration in value, or None. If value states two DIFFERENT durations
    (a block whose sub-labels we did not recognize), return None instead of
    silently taking the first one."""
    found = []
    for pattern, build in _DURATION_PATTERNS:
        for m in pattern.finditer(value):
            built = build(m.group(1) if m.groups() else None)
            if built not in found:
                found.append(built)
    return found[0] if len(found) == 1 else None


def has_period_label(text: str) -> bool:
    return bool(_PERIOD_LABEL.search(text))


def find_phase_durations(text: str) -> list[dict]:
    """Return [{"label": str|None, "phase": "initial"|"continuation"|None, "duration": {...}}, ...]
    for every duration stated in a Coverage Period / Approval Duration block.

    phase is None when the block gives a single unlabeled value (it applies to
    every phase) or when the sub-label is not an initial/continuation word
    (e.g. "Prophylaxis of acute GVHD: 1 month"). Never guesses: a value that
    matches no known pattern is simply not returned."""
    entries: list[dict] = []
    for label_match in _PERIOD_LABEL.finditer(text):
        tail = text[label_match.end(): label_match.end() + _MAX_BLOCK_CHARS]
        stop = _BLOCK_STOP.search(tail)
        block = tail[: stop.start()] if stop else tail

        subs = list(_SUBLABEL.finditer(block))
        if not subs:
            duration = _parse_duration_value(block)
            if duration:
                entries.append({"label": None, "phase": None, "duration": duration})
            continue
        for i, sub in enumerate(subs):
            end = subs[i + 1].start() if i + 1 < len(subs) else len(block)
            duration = _parse_duration_value(block[sub.end():end])
            if duration:
                entries.append({"label": sub.group(1).strip(), "phase": _phase_of(sub.group(1)), "duration": duration})
    return entries


def parse_listed_conditions(full_text: str, start_marker: str, end_marker: str) -> list[str]:
    """Bullet items between two marker phrases (e.g. Blue Shield's
    "Condition(s) listed in policy" ... "Any condition not listed"). Wrapped
    bullets are joined. Returns [] when the markers are absent."""
    start = full_text.find(start_marker)
    if start == -1:
        return []
    end = full_text.find(end_marker, start)
    block = full_text[start + len(start_marker): end if end != -1 else start + 2000]
    block = block.split("\n", 1)[1] if "\n" in block else block  # drop the rest of the marker line
    items: list[str] = []
    for line in block.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("\u2022", "-", "*")):
            items.append(stripped.lstrip("\u2022-* ").strip())
        elif stripped and items:
            items[-1] += " " + stripped
    return [i for i in items if i]


def parse_place_of_service(text: str, max_items: int = 10) -> list[str]:
    """The plain list that follows a "Place of Service" label (a list, so code can read it exactly).
    Stops at the first blank line after at least one item, or after max_items. [] if no such label."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.fullmatch(r"\s*Place of Service:?\s*", line, flags=re.IGNORECASE):
            items: list[str] = []
            for follow in lines[i + 1:]:
                follow = follow.strip()
                if not follow:
                    if items:
                        break
                    continue
                if len(follow) > 90:
                    break
                items.append(follow)
                if len(items) >= max_items:
                    break
            return items
    return []
