"""Deterministic clean-up of the model's raw criteria output.

The model is good at reading the policy but inconsistent about housekeeping:
it invents different parameter key names from criterion to criterion, copies
typos from the source, and guesses whether a requirement is "critical" or
"supporting". None of that needs judgment, so code does it, the same way on
every run and every payer.

DECISIONS IN THIS FILE THAT ARE NOT FROM A POLICY FILE (review them):
  * the canonical parameter key names (CANONICAL_PARAM_KEYS)
  * the rule "everything the policy states is critical unless the sentence
    itself is hedged" (HEDGE_WORDS)
  * the list of known drug brand names used for typo repair (KNOWN_DRUG_NAMES)
"""
from __future__ import annotations

import difflib
import re

# old/variant key -> the one key Phase 2 should read. Order: variant -> canonical.
CANONICAL_PARAM_KEYS: dict[str, str] = {
    "age_minimum_years": "age_years_min",
    "age_min_years": "age_years_min",
    "age_years_minimum": "age_years_min",
    "min_age_years": "age_years_min",
    "minimum_age_years": "age_years_min",
    "age_maximum_years": "age_years_max",
    "age_max_years": "age_years_max",
    "max_age_years": "age_years_max",
    "excludes_combination_with_examples": "examples",
    "example_drugs": "examples",
    "drug_examples": "examples",
    "examples_list": "examples",
    "specialties": "accepted_specialties",
    "prescriber_specialties": "accepted_specialties",
    "duration_months": "required_duration_months",
    "trial_duration_months": "required_duration_months",
    "required_trial_duration_months": "required_duration_months",
    "min_value": "value_min",
    "max_value": "value_max",
    "units": "unit",
    "frequency_options": "frequency_options",  # kept as is; listed so the vocabulary is complete
}

# Only a hedged sentence may be "supporting". Everything else the policy lists is a requirement.
HEDGE_WORDS = re.compile(
    r"\b(preferably|ideally|if available|when possible|where possible|consider(?:ed|ation)?|optional(?:ly)?)\b",
    re.IGNORECASE,
)

# Brand names that show up as drug examples in policies. Extend freely; a name is only
# "repaired" when it is NOT in this list and is a very close spelling of one that is.
KNOWN_DRUG_NAMES = (
    "Dupixent", "Nucala", "Fasenra", "Cinqair", "Tezspire", "Xolair", "Rhapsido", "Adbry", "Ebglyss",
    "Nemluvio", "Cimzia", "Orencia", "Simponi", "Simponi Aria", "Humira", "Enbrel", "Remicade", "Stelara",
    "Cosentyx", "Taltz", "Skyrizi", "Tremfya", "Actemra", "Kevzara", "Kineret", "Rinvoq", "Xeljanz",
    "Olumiant", "Entyvio", "Avsola", "Inflectra", "Renflexis", "Otezla", "Sotyktu", "Bimzelx", "Ilumya",
    "Siliq", "Kenalog", "Benlysta", "Saphnelo", "Ilaris", "Arcalyst", "Hyrimoz", "Hadlima", "Yusimry",
    "Cyltezo", "Amjevita", "Idacio", "Hulio", "Abrilada", "Yuflyma", "Erelzi", "Eticovo", "Ocrevus",
)
_KNOWN_LOWER = {n.lower(): n for n in KNOWN_DRUG_NAMES}

_EMPTY = (None, "", [], {})


def _walk(node: dict):
    """Yield every criterion dict under a node (groups are traversed)."""
    if not isinstance(node, dict):
        return
    if node.get("node_type") == "criterion":
        yield node
    for child in node.get("children", []) or []:
        yield from _walk(child)
    for key in ("options", "branches"):
        for child in node.get(key, []) or []:
            yield from _walk(child)


def _iter_criteria(raw: dict):
    for cs in raw.get("criteria_sets", []) or []:
        yield from _walk(cs.get("root"))


def canonicalize_parameters(criterion: dict) -> list[str]:
    params = criterion.get("parameters")
    if not isinstance(params, dict):
        return []
    notes: list[str] = []
    for old, new in CANONICAL_PARAM_KEYS.items():
        if old not in params:
            continue
        value = params.pop(old)
        if new in params and isinstance(params[new], list) and isinstance(value, list):
            params[new] = params[new] + [v for v in value if v not in params[new]]
        elif new not in params:
            params[new] = value
        notes.append(f"{criterion.get('criterion_id')}: parameter {old} -> {new}")
    for key in [k for k, v in params.items() if v in _EMPTY and v is not False and v != 0]:
        del params[key]
    return notes


_ROUTES = (("subcutaneous", "subcutaneous"), ("intravenous", "intravenous"), ("intramuscular", "intramuscular"),
           ("oral", "oral"), ("inhal", "inhalation"), ("topical", "topical"))


def normalize_route(criterion: dict) -> list[str]:
    params = criterion.get("parameters")
    if not isinstance(params, dict) or not isinstance(params.get("route"), str):
        return []
    low = params["route"].lower()
    for needle, canonical in _ROUTES:
        if needle in low and params["route"] != canonical:
            old, params["route"] = params["route"], canonical
            return [f"{criterion.get('criterion_id')}: route {old!r} -> {canonical!r}"]
    return []


def set_criticality(criterion: dict) -> list[str]:
    text = f"{criterion.get('source_quote', '')} {criterion.get('description', '')}"
    wanted = "supporting" if HEDGE_WORDS.search(text) else "critical"
    if criterion.get("criticality") == wanted:
        return []
    old = criterion.get("criticality")
    criterion["criticality"] = wanted
    return [f"{criterion.get('criterion_id')}: criticality {old} -> {wanted}"]


def fix_drug_name_typos(criterion: dict) -> list[str]:
    params = criterion.get("parameters")
    if not isinstance(params, dict) or not isinstance(params.get("examples"), list):
        return []
    notes: list[str] = []
    fixed: list = []
    for item in params["examples"]:
        if isinstance(item, str) and item.lower() not in _KNOWN_LOWER and " " not in item.strip():
            close = difflib.get_close_matches(item.lower(), list(_KNOWN_LOWER), n=1, cutoff=0.86)
            if close:
                good = _KNOWN_LOWER[close[0]]
                notes.append(f"{criterion.get('criterion_id')}: drug name typo {item!r} -> {good!r}")
                # source_quote is left alone: it must stay verbatim so it can still be located in the PDF.
                if isinstance(criterion.get("description"), str):
                    criterion["description"] = criterion["description"].replace(item, good)
                item = good
        fixed.append(item)
    params["examples"] = fixed
    return notes


def normalize_raw(raw: dict) -> list[str]:
    """Apply every clean-up to one indication's raw output, in place.
    Returns a note per change so nothing is altered silently."""
    notes: list[str] = []
    for criterion in _iter_criteria(raw):
        notes += canonicalize_parameters(criterion)
        notes += normalize_route(criterion)
        notes += fix_drug_name_typos(criterion)
        notes += set_criticality(criterion)
    return notes


_PAREN = re.compile(r"\([^)]*\)")


def slugify_indication(name: str) -> str:
    """Stable id from the indication's own name: same name -> same id, every run.
    Parenthetical abbreviations and anything after the first comma are dropped."""
    base = _PAREN.sub(" ", name).split(",")[0]
    slug = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")
    return slug or "indication"


def count_criteria(raw: dict) -> int:
    return sum(1 for _ in _iter_criteria(raw))
