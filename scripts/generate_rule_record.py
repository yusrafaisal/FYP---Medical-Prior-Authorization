"""Generate ONE full rule_record JSON from a policy PDF using the v2 pipeline.

NOT a pytest test -- makes real API calls, costs real tokens. Output is
written to rule_records/pipeline_v2/, a separate directory from the
existing rule_records/ files your teammates are using for patient-data
mapping, so nothing they depend on is touched.

Usage:
    py -3 scripts/generate_rule_record.py <pdf_path> <payer_id> <drug_slug>

Example:
    py -3 scripts/generate_rule_record.py drug-payer_policies/Blue-Shield/tezspire_blueshield.pdf blue_shield tezspire
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core
from extract_generic import extract_gate_generic, extract_hcpcs_cpt_generic, infer_drug_info
from pipeline import chunker, ingest, orchestrate, payer_profile

MODEL = "gpt-5-mini"
PRICE_PER_1M_INPUT = 0.25
PRICE_PER_1M_OUTPUT = 2.00
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "rule_records" / "pipeline_v2"


def cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * PRICE_PER_1M_INPUT + (completion_tokens / 1_000_000) * PRICE_PER_1M_OUTPUT


def resolve_line_of_business(profile: dict, detected: payer_profile.DetectedTemplate) -> str:
    if detected.line_of_business is None:
        return "unknown"
    template = detected.template
    variant = template.get("line_of_business_variants", {}).get(detected.line_of_business, {})
    return variant.get("line_of_business", detected.line_of_business)


def main():
    pdf_path, payer_id, drug_slug = sys.argv[1], sys.argv[2], sys.argv[3]

    total_prompt_tokens = 0
    total_completion_tokens = 0

    doc = ingest.extract_pages(pdf_path)
    profile = payer_profile.load_profile(payer_id)
    detected = payer_profile.detect_template(profile, doc.full_text)
    lob = resolve_line_of_business(profile, detected)
    print(f"template={detected.template_id} lob={lob}")

    # --- envelope fields: metadata, drug identity, benefit routing, codes ---
    # These reuse core.py / extract_generic.py's existing deterministic-first
    # functions -- they were not the buggy part of the old pipeline, only
    # segmentation/criteria-extraction/validation were (see CLAUDE.md).
    chunks = chunker.chunk_by_headings(doc, detected.template["section_map"])
    kept = chunker.kept_chunks(chunks)
    sections_for_metadata = {c.label: c.text for c in kept}
    first_pages_text = doc.pages[0].text + (doc.pages[1].text if len(doc.pages) > 1 else "")

    metadata = core.extract_metadata(
        first_pages_text, doc.full_text, sections_for_metadata, payer_id, lob, doc.sha256, pdf_path,
        detected.template,
    )

    drug_info = infer_drug_info(doc.full_text, drug_slug)

    gate = extract_gate_generic(doc.full_text)

    codes_present = detected.template.get("codes_present", {})
    hcpcs_codes = []
    if codes_present.get("hcpcs"):
        codes_text = sections_for_metadata.get("drug_details") or sections_for_metadata.get("codes") or doc.full_text[:3000]
        hcpcs_result = extract_hcpcs_cpt_generic(codes_text)
        hcpcs_codes = hcpcs_result.get("hcpcs_codes", [])

    # --- indications: the v2 extraction + check-and-repair loop ---
    doc_result = orchestrate.extract_document(pdf_path, payer_id, model=MODEL)
    total_prompt_tokens += doc_result.total_prompt_tokens
    total_completion_tokens += doc_result.total_completion_tokens

    indications = []
    auto_flags = []
    for ind in doc_result.indications:
        indications.append(ind.raw | {"indication_id": ind.indication_id})
        for gi in ind.grounding_issues:
            auto_flags.append(f"{ind.indication_id}.{gi.criterion_id}: {gi.message}")
        for pi in ind.profile_issues:
            msg = pi.message if hasattr(pi, "message") else str(pi)
            auto_flags.append(f"{ind.indication_id}: {msg}")

    exclusion_section = detected.template.get("exclusion_section", {})
    exclusions = []  # this payer/template has no dedicated exclusion section (see profile);
    # exclusions are embedded as combination_exclusion criteria inside the tree instead.
    if exclusion_section.get("present") is True:
        auto_flags.append(
            "NOTE: this template's profile says exclusion_section.present=true but the v2 "
            "pipeline does not yet extract a record-level exclusions list -- review manually."
        )

    record = {
        "$schema": "rule_record_v2",
        "record_id": f"{drug_slug}__{payer_id}__{lob}",
        "status": "draft",
        "policy_source": metadata,
        "service": {
            "drug_name": drug_info.get("drug_name", drug_slug),
            "generic_name": drug_info.get("generic_name", ""),
            "manufacturer": drug_info.get("manufacturer"),
            "route": drug_info.get("route", "other"),
            "hcpcs_codes": hcpcs_codes,
            "admin_cpt_codes": [],
        },
        "payer": {"payer_id": payer_id, "payer_name": profile.get("payer_name", payer_id)},
        "benefit_routing": gate,
        "indications": indications,
        "exclusions": exclusions,
        "review": {
            "notes": [f"Generated by pipeline-v2 ({MODEL}) on {date.today()}. NOT human-reviewed yet."],
            "auto_flags": auto_flags,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{record['record_id']}.json"
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    doc_cost = cost(total_prompt_tokens, total_completion_tokens)
    print(f"Wrote {out_path}")
    print(f"tokens: prompt={total_prompt_tokens} completion={total_completion_tokens} (${doc_cost:.5f})")
    print(f"auto_flags: {len(auto_flags)}")


if __name__ == "__main__":
    main()
