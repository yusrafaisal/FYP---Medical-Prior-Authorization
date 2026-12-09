"""Load payer profiles and pick the right template for a document.

No LLM calls here. Template/line-of-business detection is plain substring
matching against payer_profiles/<payer_id>.json, run once per document
before any extraction call, so "which rules apply" is never guessed by a
model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PROFILES_DIR = Path(__file__).resolve().parent.parent / "payer_profiles"


class ProfileError(Exception):
    pass


class TemplateDetectionError(ProfileError):
    pass


@dataclass(frozen=True)
class DetectedTemplate:
    payer_id: str
    template_id: str
    template: dict
    line_of_business: str | None = None


def load_profile(payer_id: str) -> dict:
    path = PROFILES_DIR / f"{payer_id}.json"
    if not path.exists():
        raise ProfileError(f"No payer profile for '{payer_id}' at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_payer_ids() -> list[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


def detect_template(profile: dict, text: str) -> DetectedTemplate:
    """Pick the template whose detect.must_contain_any matches the text.

    Raises TemplateDetectionError if zero or more than one template matches,
    rather than silently guessing (fail loud, per the project's no-silent-
    drop rule).
    """
    matches = []
    for template in profile["templates"]:
        needles = template["detect"].get("must_contain_any", [])
        if any(n in text for n in needles):
            matches.append(template)

    if not matches:
        raise TemplateDetectionError(
            f"No template of payer '{profile['payer_id']}' matched this document. "
            f"Tried: {[t['template_id'] for t in profile['templates']]}"
        )
    if len(matches) > 1:
        raise TemplateDetectionError(
            f"Ambiguous template match for payer '{profile['payer_id']}': "
            f"{[t['template_id'] for t in matches]} all matched. "
            "Tighten detect.must_contain_any for these templates."
        )

    template = matches[0]
    return DetectedTemplate(
        payer_id=profile["payer_id"],
        template_id=template["template_id"],
        template=template,
        line_of_business=detect_line_of_business(template, text),
    )


def detect_line_of_business(template: dict, text: str) -> str | None:
    variants = template.get("line_of_business_variants")
    if not variants:
        return None

    matches = [
        key for key, variant in variants.items()
        if any(m in text for m in variant.get("match", []))
    ]
    if len(matches) == 1:
        return matches[0]
    # Zero or multiple matches: unknown line of business. The caller decides
    # whether that's fatal; we don't guess one.
    return None
