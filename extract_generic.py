"""
Medical Prior Authorization — Generic Rule Record Extractor
Works for ANY payer's drug coverage policy, for ANY in-scope drug.

Why this file exists:
  The old pipeline (extract_uhc.py, extract_cigna.py) hardcoded a Python regex per payer
  to chop the policy PDF into one chunk per disease/indication, BEFORE sending it to the LLM.
  That regex was the only truly payer-specific code — and it breaks the moment a new payer
  writes its policy in a different layout (prose headings vs numbered list vs table rows).

  This file removes that regex entirely. Instead, the LLM does indication-splitting AND
  criteria-extraction, in two calls:
    Call 1 (segment):  "here is the whole policy — list every indication it covers, and give
                         me back the verbatim text for each one."
    Call 2 (extract):  "here is the text for ONE indication — extract its criteria into our
                         rule-record schema."
  Call 2 is almost identical to the old CRITERIA_SYSTEM prompt (it was already payer-agnostic).
  Call 1 is new, and it's what replaces the old per-payer regex.

  The only thing that changes per payer now is a small plain-English "hints" file
  (payer_hints/<payer_id>.txt) — NOT code. It tells the LLM about quirks specific to that
  payer's document (e.g. Cigna references a separate PSM document for step therapy; Humana
  splits by Part B vs Part D; Aetna keeps "Continuation of Therapy" in its own section at the
  end instead of repeating it per indication). Adding a payer = writing a template JSON
  (already required) + optionally a hints .txt — never a new .py file.

Usage:
    python extract_generic.py --pdf policies/cimzia_aetna.pdf --payer aetna --drug cimzia --lob commercial
"""

from core import *

PAYER_HINTS_DIR = Path(__file__).parent / "payer_hints"


def load_payer_hints(payer_id: str) -> str:
    """Small plain-English notes file per payer. Optional — if it doesn't exist, the LLM
    just works from the raw document text with no extra hints."""
    path = PAYER_HINTS_DIR / f"{payer_id}.txt"
    return path.read_text().strip() if path.exists() else "(none)"


# ── Call 0: Figure out what drug this is, dynamically (no code edit needed for a new drug) ───
DRUG_INFO_SYSTEM = """You are reading the start of a health-insurance drug coverage policy.

The caller is asking about a specific product named (as a slug) "{drug_slug}". Some policies
cover more than one co-branded or biosimilar product under a single document (e.g. a brand name
and its biosimilar share one policy) — when that happens, identify the entry that actually
matches "{drug_slug}", not just whichever product the document happens to list or mention first.

Return ONLY valid JSON:
{{
  "drug_name": string,
  "generic_name": string,
  "manufacturer": string | null,
  "route": "iv_infusion" | "subcutaneous_injection" | "intramuscular_injection" | "oral" | "other"
}}
Base "route" strictly on how the policy itself describes administration (e.g. "administered by
intravenous (IV) infusion" -> iv_infusion, "subcutaneous injection" -> subcutaneous_injection,
"oral tablet"/"orally" -> oral). If the text doesn't say, use "other" rather than guessing."""


def infer_drug_info(full_text: str, drug_slug: str) -> dict:
    """Drug identity + route, derived from the policy text itself — not a hardcoded dict.
    core.DRUG_INFO is checked first only as a free shortcut for the 3 drugs already in scope
    (skips an LLM call when we already know the answer); any drug not in it is handled purely
    by reading the document, so a new drug never requires editing core.py.

    drug_slug is passed into the prompt itself (not just used for the DRUG_INFO lookup) so that
    a policy covering multiple co-branded/biosimilar products (e.g. a brand + its biosimilar
    under one combined policy) resolves to the one actually requested, instead of whichever one
    the document happens to mention first."""
    static = DRUG_INFO.get(drug_slug, {})
    if static.get("route"):
        return static
    try:
        system = DRUG_INFO_SYSTEM.format(drug_slug=drug_slug)
        inferred = llm_json(system, full_text[:6000])
        if not isinstance(inferred, dict):
            inferred = {}
    except Exception as e:
        print(f"        WARNING: drug-info inference failed: {e}")
        inferred = {}
    # Static entry (when present) wins field-by-field; the LLM fills in whatever is missing
    # (this is what lets us add "route" to the static dict later without losing the fallback).
    merged = {**inferred, **static}
    merged.setdefault("drug_name", drug_slug)
    merged.setdefault("generic_name", "")
    merged.setdefault("route", inferred.get("route", "other"))
    return merged


# ── Call 1: Segment the document into per-indication chunks ──────────────────────────────────
SEGMENT_SYSTEM = """You are given the full text of a health-insurance drug coverage policy for {drug_name} ({generic_name}).

Your job: identify EVERY medical indication/condition this policy covers for {drug_name},
no matter how the document is laid out — it might use disease headings with prose bullets,
a numbered list (1, 2, 3...), a table with "Criteria #1/#2/#3" rows, or lettered/nested
sub-criteria. Read the whole document; do not assume one layout.

For each indication found, return the indication's name and the COMPLETE verbatim text that
describes it — every criterion, dosing rule, duration, and any renewal/continuation language
tied to that indication (even if that language appears in a separate section elsewhere in the
document, such as a general "Continuation of Therapy" section at the end — in that case, note
in continuation_text_elsewhere that such a section exists and include its heading).

Known indication ids for this drug, use these ids when they match (invent a short snake_case
id only for an indication not in this list): {known_indication_ids}

PAYER-SPECIFIC NOTES for this document:
{payer_hints}

Return ONLY valid JSON, a list:
[
  {{
    "indication_id": "ra",
    "indication_name": "Rheumatoid Arthritis",
    "verbatim_text": "<all criteria/dosing/duration text for this indication>",
    "continuation_text_elsewhere": "<verbatim text from a separate continuation/renewal section, or null>"
  }}
]
Do not summarize or paraphrase verbatim_text — copy it directly from the source."""


def segment_indications(full_text: str, drug: str, payer_id: str, drug_info: dict) -> list[dict]:
    # known_ids is an optional consistency hint (keeps ids like "ra"/"psa" matching existing
    # rule_records for the 3 drugs already in scope) — it's never required. For a drug with no
    # INDICATIONS entry this is just an empty list, and the LLM is already instructed above to
    # invent a snake_case id for anything not in it, so a brand-new drug/disease still works.
    known_ids = [ind_id for ind_id, _ in INDICATIONS.get(drug, [])]
    system = SEGMENT_SYSTEM.format(
        drug_name=drug_info.get("drug_name", drug),
        generic_name=drug_info.get("generic_name", ""),
        known_indication_ids=known_ids,
        payer_hints=load_payer_hints(payer_id),
    )
    # Policies run long; send in one call up to a generous cap, since GPT-4o's context
    # comfortably covers a ~20-page policy. If a document is ever longer than this, split by
    # raw page count (not by payer-specific headings) and merge results.
    result = llm_json(system, f"POLICY TEXT:\n\n{full_text[:40000]}")
    return result if isinstance(result, list) else []


# ── Call 2: Extract criteria for ONE indication (payer-agnostic — same prompt for everyone) ──
CRITERIA_SYSTEM = """You are extracting prior authorization criteria from a payer medical/pharmacy benefit drug policy into structured JSON.

You will be given the text for ONE indication (one medical condition). Extract ALL criteria
sets present for it — there can be up to 4:
  1. proven × initial            (or just "initial" if this payer has no proven/MN split)
  2. proven × continuation
  3. medically_necessary × initial
  4. medically_necessary × continuation

If the payer's document does not distinguish "proven" from "medically necessary" (most
payers don't — only UHC-style documents do), use tier "medically_necessary" for everything.

If a separate "continuation of therapy" / "renewal" / "reauthorization" text block was
supplied separately from the main indication text, build the continuation criteria set from
it (combined with any criteria from the main block that still apply, such as dosing).

Return ONLY valid JSON — a list of criteria set objects, no prose, no markdown fences:
[
  {
    "tier": "proven" | "medically_necessary",
    "therapy_phase": "initial" | "continuation",
    "auth_duration_months": integer | null,
    "auth_duration_unit": "months" | "doses",
    "root": <criterion_node>
  }
]

criterion_node is one of:
- Group: {"node_type":"group","operator":"ALL"|"ANY","label":string,"children":[...criterion_nodes]}
- Leaf:  {
    "node_type":"criterion",
    "criterion_id":"<indication_id>.<tier_short>.<phase_short>.<short_name>",
    "criterion_type": one of [diagnosis, step_therapy, prior_biologic_exposure, currently_on_drug, combination_exclusion, prescriber_specialty, attestation, dosing_per_fda_label, positive_clinical_response, age_requirement, screening_or_lab, procedure_requirement],
    "description": string (quote policy language as closely as possible),
    "criticality": "critical" | "supporting",
    "parameters": object | null,
    "chart_fact_key": string,
    "fhir_resource_hint": "Condition"|"MedicationStatement"|"MedicationRequest"|"MedicationAdministration"|"Observation"|"Practitioner"|"Coverage"|null,
    "documentation_examples": [string],
    "source": {"page": integer|null, "section": string, "policy": string|null}
  }

STRICT RULES — follow every one:

1. EXTRACT ALL SETS PRESENT. Never return only one set when the text contains more.
2. chart_fact_key is REQUIRED on every leaf — snake_case, describing what Phase 2's chart
   matcher needs to look up (e.g. "diagnosis_ra_active", "prior_dmard_trial",
   "concurrent_immunomodulators", "prescriber_specialty", "positive_clinical_response").
3. combination_exclusion parameters MUST include "excluded_drugs" (every specific drug name
   mentioned, brand and generic, never summarized) and "same_indication_scope": true|false.
4. step_therapy parameters MUST include "min_trial_days" (integer or null),
   "at_max_dose_required" (bool), "contraindication_excuses_trial" (bool).
5. Also extract age_requirement, screening_or_lab (biomarkers, labs, imaging, PASI/BSA scores,
   TB tests, etc.) and procedure_requirement criteria whenever the text requires them — these
   appear in some payers (e.g. Aetna's RF/anti-CCP biomarker path, Blue Shield's PASI/BSA
   thresholds) and not others.
6. diagnosis criterion: put severity qualifier in parameters as {"severity_qualifier": "..."}.
7. prescriber_specialty: parameters as {"accepted_specialties": [...]}.
8. "all of the following" -> operator ALL. "one of the following"/"any of the following" ->
   operator ANY. Preserve nesting exactly as the source text nests it (a payer may nest an ANY
   group inside an ALL group inside another ANY group — do not flatten).
9. Never invent a criterion not present in the text. Use null for parameters only when no
   structured parameters apply."""


def extract_criteria_for_indication(ind: dict, drug: str) -> list:
    text = ind["verbatim_text"]
    if ind.get("continuation_text_elsewhere"):
        text += "\n\n[CONTINUATION/RENEWAL SECTION]\n" + ind["continuation_text_elsewhere"]

    prompt = f"""Drug: {drug}
Indication: {ind['indication_name']} (indication_id: {ind['indication_id']})

Policy text for this indication:
{text[:9000]}

Extract all criteria sets for {ind['indication_name']} ONLY."""
    try:
        return llm_json(CRITERIA_SYSTEM, prompt)
    except Exception as e:
        print(f"        WARNING: criteria extraction failed for {ind['indication_name']}: {e}")
        return []


# ── Codes & exclusions: same idea, generic prompts (payer layout doesn't matter to an LLM) ────
# NOTE on how this got here: codes used to be extracted leaf-by-leaf (every individual ICD-10
# code like K50.00, K50.011, K50.012... transcribed per indication). That's the wrong level of
# granularity for what this pipeline actually needs: Phase 2 (chart matching) only has to decide
# WHICH indication's criteria apply to a patient's billed diagnosis code -- a routing decision,
# answered by checking whether the patient's code starts with a known category (K50 = Crohn's,
# M05/M06 = RA, M08 = PJIA, etc.), not by an exact match against a stored leaf-level list. The
# granular leaf codes aren't payer-specific knowledge either -- they're the same public ICD-10-CM
# code set every payer draws from (CMS publishes it); if a UI or claims cross-check ever needs
# full code-to-description detail, that should come from a static CMS ICD-10-CM reference table,
# not be re-derived via LLM transcription of one payer's PDF appendix each time.
# Extracting categories instead of leaf codes also fixes the earlier scaling/completeness bug at
# its root rather than working around it: a handful of 3-5 character categories per indication
# stays small (bounded by the NUMBER OF INDICATIONS, not by how many leaf rows the payer's table
# happens to spell out), so this is back to a single call across every indication, safely.
HCPCS_CPT_SYSTEM = """Extract HCPCS/J-codes and administration CPT codes from this payer policy
text.

CRITICAL: only return a code that is LITERALLY printed in the text below, copied exactly as it
appears. Never supply a code from your own general medical knowledge of the drug, even if you
are confident it is the correct or commonly-used code. If the policy genuinely does not include
a CPT table, the correct answer is an empty array, not a plausible-sounding code you recall.

Return ONLY valid JSON:
{"hcpcs_codes": [{"code": string, "description": string}], "admin_cpt_codes": [string]}
Return empty arrays if none found."""

ICD10_CATEGORY_SYSTEM = """Extract the ICD-10 diagnosis code CATEGORY (or categories) each
indication maps to in this payer policy's code table.

A "category" is the short ICD-10 prefix a patient's billed code would need to start with to
belong here — usually the 3-character chapter code (e.g. "K50" for Crohn's disease, "M08" for
polyarticular juvenile idiopathic arthritis), or a specific subdivision ONLY when the table
itself narrows to one (e.g. "L40.5" if the table's Psoriatic Arthritis section only lists
L40.50-L40.59 rows and not L40.0). Do NOT enumerate individual leaf-level codes one by one
(e.g. do not list "K50.00", "K50.011", "K50.012"... separately) even though the table itself may
print them that way — collapse them to the shared category they all start with.

If two indications share the same broad category but the table visually distinguishes them by
subdivision (e.g. L40.0 = Plaque Psoriasis vs L40.50-L40.59 = Psoriatic Arthritis), use the
narrower subdivision for each so they don't overlap. If no such distinction exists in the table,
use the broader shared category under whichever indication the table groups it with.

Indications this policy covers for this drug: {indication_ids}

CRITICAL: only return a category that is actually backed by codes LITERALLY printed in the text
below. Never supply a category from your own general medical knowledge of the condition.

Return ONLY valid JSON:
{{"icd10_by_indication": {{"<indication_id>": [{{"code": "<category, e.g. K50 or L40.5>", "description": "<what this category covers, in your own words>"}}]}}}}
Include every indication id listed above as a key, with an empty list if the table doesn't
clearly back any category for it (or there's no ICD-10 table at all)."""


def extract_hcpcs_cpt_generic(codes_section: str) -> dict:
    try:
        return llm_json(HCPCS_CPT_SYSTEM, codes_section)
    except Exception as e:
        print(f"        WARNING: HCPCS/CPT extraction failed: {e}")
        return {"hcpcs_codes": [], "admin_cpt_codes": []}


def extract_icd10_categories(codes_section: str, segments: list[dict]) -> dict[str, list[dict]]:
    indication_ids = [s["indication_id"] for s in segments]
    system = ICD10_CATEGORY_SYSTEM.format(indication_ids=indication_ids)
    try:
        result = llm_json(system, codes_section)
        by_ind = result.get("icd10_by_indication", {}) if isinstance(result, dict) else {}
    except Exception as e:
        print(f"        WARNING: ICD-10 category extraction failed: {e}")
        by_ind = {}
    return {
        ind_id: (by_ind.get(ind_id) if isinstance(by_ind.get(ind_id), list) else [])
        for ind_id in indication_ids
    }


def _find_codes_section(full_text: str, window_chars: int = 30000) -> str:
    """Locate the actual code-table section instead of blindly slicing the head of the
    document. A policy covering several indications (e.g. UHC's Cimzia policy covers 6) can
    run many pages of Coverage Rationale BEFORE its "Applicable Codes" table even starts --
    for that document the table begins around page 6-7, well past a fixed small character
    cutoff. Taking the head of the document in that case feeds the codes LLM call a window
    that never contains the code table at all, and it falls back to general medical knowledge
    (producing invented "range" codes) instead of literal extraction -- this is what happened
    on the Cimzia/UHC rerun. Searching for the section's own heading (payer-agnostic: these
    headings are consistent across payers even though the surrounding layout isn't) finds the
    real table regardless of how long the preceding clinical-criteria text is."""
    headers = [
        "applicable codes", "coding information", "billing and coding",
        "procedure codes", "hcpcs code", "hcpcs codes", "diagnosis code",
        "reimbursement information", "related codes", "code list",
    ]
    lower = full_text.lower()
    earliest = None
    for h in headers:
        idx = lower.find(h)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        start = max(0, earliest - 500)  # a little context before the heading itself
        return full_text[start:start + window_chars]
    # No recognizable heading found (shorter/unusual-layout policy) -- fall back to the head
    # of the document, since some payers do put a short code list up front.
    return full_text[:window_chars]


# ── Post-extraction verification: deterministic, non-LLM sanity check ────────────────────────
def verify_record(record: dict, full_text: str) -> list[str]:
    """Cross-check every code and the drug name against the literal source text. This can't
    catch everything (a wrong criteria interpretation still needs a human either way), but it
    catches exactly the failure mode hit twice now -- a fabricated or summarized code the LLM
    produced instead of extracting it -- automatically and for free, so a human reviewer only
    has to look at what's flagged instead of re-deriving the whole record against the PDF by
    hand every time. Returns a list of flag strings; empty means nothing suspicious was found
    (not a guarantee of correctness -- criteria logic still needs review)."""
    flags = []

    def check_code(code: str, where: str):
        if not code:
            return
        if "-" in code and any(ch.isdigit() for ch in code):
            flags.append(f"{where}: '{code}' looks like an invented range rather than a "
                          f"literal code — verify against source")
        elif code not in full_text:
            flags.append(f"{where}: code '{code}' not found verbatim in source text")

    for c in record["service"].get("hcpcs_codes", []):
        check_code(c.get("code", ""), "service.hcpcs_codes")
    for c in record["service"].get("admin_cpt_codes", []):
        code = c if isinstance(c, str) else c.get("code", "")
        check_code(code, "service.admin_cpt_codes")

    drug_name = record["service"].get("drug_name") or ""
    if drug_name and drug_name not in full_text:
        flags.append(f"service.drug_name: '{drug_name}' not found verbatim in source text")

    for ind in record.get("indications", []):
        for c in ind.get("icd10_codes", []):
            check_code(c.get("code", ""), f"indications[{ind['indication_id']}].icd10_codes")

    return flags


GATE_SYSTEM = """Extract benefit routing info from the administrative part of this payer policy
(medical vs pharmacy benefit, self-administered vs provider-administered product, site of care, billing).
Return ONLY valid JSON:
{"benefit_type": "medical"|"pharmacy", "applies_to_this_request": true|false,
 "routing_notes": string|null, "site_of_care_policy_link": string|null,
 "medicare_advantage_precedence": string|null,
 "self_administration_note": string|null,
 "preferred_site_of_service": {"text": string, "settings": [string]}|null,
 "billing_requirements": [string],
 "site_of_care_applies_when": string|null,
 "site_of_care_criteria": [{"text": string, "one_of": [string]}],
 "unlisted_conditions_rule": string|null}
Rules (every item below has its own field, so none of them may be left only in routing_notes or dropped):
- routing_notes: documentation the prescriber must give to use this product under this benefit (for example
  "include medical rationale why the patient cannot use the self-administered pen"), the sentence about the
  member's specific benefit, and any cross-reference to another policy. Copy the wording, do not shorten it.
- self_administration_note: any statement that self-administration may be covered under a different (for
  example pharmacy) benefit. null if none.
- preferred_site_of_service: any statement that certain plans prefer or require a setting (home, office,
  independent infusion center, ...). text = the sentence as written, settings = each setting named.
- billing_requirements: each billing or coding requirement, one string each (for example that the HCPCS code
  AND the NDC are both required to process a claim).
- site_of_care_applies_when: the condition stated BEFORE a numbered list of site-of-care reasons (for
  example "member cannot use the preferred setting AND meets ONE of the following"). null if none.
- site_of_care_criteria: each numbered/lettered condition under a hospital-outpatient or site-of-care rule, one
  object each, [] if none. text = the condition with all of its qualifying wording kept (for example "(allowed
  for first month)", "Subsequent doses will require ...", "despite receiving premedication such as ..."). If a
  condition introduces its own sub-list ("as evidenced by one of the following: a. b. c."), put the sub-items in
  one_of, one string each; otherwise one_of is []. Also note in the item text if supporting documentation is
  required.
- unlisted_conditions_rule: any statement about how uses NOT listed in the policy are handled (for example
  that they are reviewed individually under a named law or process). null if none.
- medicare_advantage_precedence: ONLY explicit text saying how Medicare Advantage coverage takes precedence;
  null otherwise. Do NOT put HCPCS or billing notes here."""

def extract_gate_generic(routing_text: str) -> dict:
    # Callers pass the drug-details + special-instructions + site-of-care text, not the first
    # 2000 characters of the file (which cut off the routing rules on Tezspire and Xolair).
    return llm_json(GATE_SYSTEM, routing_text[:12000])


EXCLUSIONS_SYSTEM = """Extract any indications/uses explicitly marked as not covered, unproven,
experimental, investigational, or not medically necessary. Return ONLY valid JSON:
[{"indication_name": string, "reason": "unproven"|"not_medically_necessary"|"experimental", "source": string|null}]
Return empty array if none found."""

def extract_exclusions_generic(full_text: str) -> list:
    # Exclusion language ("Conditions Not Covered" / "Unproven" sections) is usually near the
    # end of the COVERAGE section, but not necessarily near the end of the whole DOCUMENT --
    # some policies (e.g. Cigna's) append several pages of Coding Information + References
    # after it. A narrow tail window can miss it entirely, so this grabs a wide enough slice to
    # reliably include an exclusions section even behind multiple pages of references, without
    # re-introducing a payer-specific heading search.
    window = full_text[-20000:] if len(full_text) > 20000 else full_text
    return llm_json(EXCLUSIONS_SYSTEM, window)


# ── Assemble (same shape as core.build_record, but driven by segment_indications) ────────────
def build_record_generic(pdf_path: str, payer: str, drug: str, lob: str, template: dict) -> tuple[dict, list]:
    print(f"\n[1/6] Extracting text + hashing PDF...")
    full_text, first_pages_text, sha256 = extract_text(pdf_path)

    print(f"[2/6] Extracting metadata...")
    # section_map is still used here only to help find "Policy History" text for the
    # predecessor-policy regex in extract_metadata — harmless, payer templates already have it.
    sections = section_map(full_text, template) if template.get("section_map") else {}
    metadata = extract_metadata(first_pages_text, full_text, sections, payer, lob, sha256, pdf_path, template)

    print(f"[3/6] Extracting benefit routing gate...")
    benefit_routing = extract_gate_generic(full_text)

    print(f"[3b/6] Identifying drug (dynamic — no code edit needed for a new drug)...")
    drug_info = infer_drug_info(full_text, drug)
    print(f"      → {drug_info.get('drug_name')} ({drug_info.get('generic_name')}), route={drug_info.get('route')}")

    print(f"[4/6] Segmenting document into indications (LLM, not regex)...")
    segments = segment_indications(full_text, drug, payer, drug_info)
    print(f"      Found {len(segments)} indications: {[s['indication_name'] for s in segments]}")

    print(f"[5/6] Extracting criteria + codes...")
    # HCPCS/CPT: one call. ICD-10: one call, at category level across all indications at once
    # (see the note above HCPCS_CPT_SYSTEM) -- output stays small regardless of how many leaf
    # codes the payer's table happens to enumerate, since categories per indication are few.
    codes_section = _find_codes_section(full_text)
    hcpcs_cpt = extract_hcpcs_cpt_generic(codes_section)
    icd10_by_indication = extract_icd10_categories(codes_section, segments)
    exclusions = extract_exclusions_generic(full_text)

    indications = []
    for ind in segments:
        print(f"      → {ind['indication_name']}")
        criteria_sets = extract_criteria_for_indication(ind, drug)
        icd10 = icd10_by_indication.get(ind["indication_id"], [])
        indications.append({
            "indication_id": ind["indication_id"],
            "indication_name": ind["indication_name"],
            "coverage_status": "covered",
            "icd10_codes": icd10,
            "prescriber_specialties_accepted": None,
            "criteria_sets": criteria_sets,
        })

    record_id = f"{drug}__{payer}__{lob}"
    record = {
        "$schema": "benefitiq/rule_record/v1",
        "record_id": record_id,
        "status": "draft",
        "policy_source": metadata,
        "service": {
            "drug_name": drug_info.get("drug_name"),
            "generic_name": drug_info.get("generic_name"),
            "manufacturer": drug_info.get("manufacturer"),
            "route": drug_info.get("route", "other"),
            "hcpcs_codes": hcpcs_cpt.get("hcpcs_codes", []),
            "admin_cpt_codes": hcpcs_cpt.get("admin_cpt_codes", []),
        },
        "payer": {
            "payer_id": payer,
            "payer_name": template.get("payer_name", payer),
            "line_of_business": lob,
            "provider_template_version": template.get("version", "1.0"),
        },
        "benefit_routing": benefit_routing,
        "indications": indications,
        "exclusions": exclusions,
        "review": {
            "reviewer": None,
            "review_date": None,
            "confidence": None,
            "notes": f"Auto-extracted by generic pipeline v1 from {Path(pdf_path).name}. Requires human review before activation.",
            "golden_cases_added": 0,
        }
    }

    print(f"[6/6] Validating + verifying codes against source text...")
    errors = validate(record)
    if errors:
        print(f"      VALIDATION ERRORS ({len(errors)}):")
        for e in errors:
            print(f"        - {e}")
    else:
        print(f"      Validation passed.")

    auto_flags = verify_record(record, full_text)
    record["review"]["auto_flags"] = auto_flags
    if auto_flags:
        print(f"      VERIFICATION FLAGS ({len(auto_flags)}) — check these specific fields against the PDF before activating:")
        for f in auto_flags:
            print(f"        - {f}")
    else:
        print(f"      No verification flags — every code and the drug name matched the source text verbatim.")

    return record, errors


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BenefitIQ Generic (payer-agnostic) Extraction Pipeline")
    parser.add_argument("--pdf",   required=True, help="Path to payer policy PDF")
    parser.add_argument("--payer", required=True, help="Payer slug (e.g. uhc, cigna, humana, aetna, bsca)")
    parser.add_argument("--drug",  required=True, help="Drug slug (orencia | cimzia | simponi_aria)")
    parser.add_argument("--lob",   required=True, help="Line of business (commercial | medicare | medicaid | ...)")
    parser.add_argument("--out",   default=None,  help="Output JSON path (default: rule_records/<record_id>.json)")
    args = parser.parse_args()

    template_path = TEMPLATES_DIR / f"{args.payer}_template.json"
    template = json.loads(template_path.read_text()) if template_path.exists() else {"payer_name": args.payer, "version": "1.0"}

    record, errors = build_record_generic(
        pdf_path=args.pdf, payer=args.payer, drug=args.drug, lob=args.lob, template=template,
    )

    out_path = args.out or Path(__file__).parent / "rule_records" / f"{record['record_id']}.json"
    Path(out_path).parent.mkdir(exist_ok=True)
    Path(out_path).write_text(json.dumps(record, indent=2))
    print(f"\nOutput written to: {out_path}")
    print(f"Status: DRAFT ({'validation errors present' if errors else 'ready for human review'})")