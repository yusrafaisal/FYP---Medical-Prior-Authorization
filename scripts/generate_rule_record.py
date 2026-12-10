"""Generate ONE full rule_record JSON from a policy PDF using the v2 pipeline.

NOT a pytest test -- makes real API calls, costs real tokens. Output is
written to rule_records/pipeline_v2/, a separate directory from the
existing rule_records/ files your teammates are using for patient-data
mapping, so nothing they depend on is touched.

Usage:
    py -3 scripts/generate_rule_record.py <pdf_path> <payer_id> <drug_slug> [--rounds N] [--budget USD] [--fast] [--no-examples]

    --fast         run every model call at low reasoning effort (quicker, slightly less careful; compare before trusting)
    --no-examples  do not show the model the verified sample records (for an A/B comparison)

Example:
    py -3 scripts/generate_rule_record.py drug-payer_policies/Blue-Shield/tezspire_blueshield.pdf blue_shield tezspire
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core
from extract_generic import extract_gate_generic, extract_hcpcs_cpt_generic, infer_drug_info
from pipeline import agent, chunker, field_extractors, ingest, llm_client, orchestrate, payer_profile

MODEL = "gpt-5-mini"
PRICE_PER_1M_INPUT = 0.25
PRICE_PER_1M_OUTPUT = 2.00
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "rule_records" / "pipeline_v2"


def cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * PRICE_PER_1M_INPUT + (completion_tokens / 1_000_000) * PRICE_PER_1M_OUTPUT


def _flag(name: str, default):
    """Read `--name value` from the command line."""
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def resolve_line_of_business(profile: dict, detected: payer_profile.DetectedTemplate) -> str:
    if detected.line_of_business is None:
        return "unknown"
    template = detected.template
    variant = template.get("line_of_business_variants", {}).get(detected.line_of_business, {})
    return variant.get("line_of_business", detected.line_of_business)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pdf_path, payer_id, drug_slug = args[0], args[1], args[2]
    # Optional: --rounds N (max fix rounds, default 2; 0 = old single gap check), --budget USD (default none)
    rounds = int(_flag("--rounds", 2))
    budget_limit = _flag("--budget", None)
    budget = agent.Budget(float(budget_limit) if budget_limit is not None else None)

    if "--fast" in sys.argv:
        os.environ["LLM_FAST"] = "1"
    if "--no-examples" in sys.argv:
        os.environ["USE_EXAMPLES"] = "0"

    t_start = time.monotonic()
    total_prompt_tokens = 0
    total_completion_tokens = 0

    doc = ingest.extract_pages(pdf_path)
    profile = payer_profile.load_profile(payer_id)
    detected = payer_profile.detect_template(profile, doc.full_text)
    lob = resolve_line_of_business(profile, detected)
    print(f"template={detected.template_id} lob={lob}")

    chunks = chunker.chunk_by_headings(doc, detected.template["section_map"])
    kept = chunker.kept_chunks(chunks)
    sections_for_metadata = {c.label: c.text for c in kept}

    def build_envelope():
        """Everything except the indications: metadata, drug identity, benefit routing, codes. These calls do not
        depend on the indication extraction (and it does not depend on them), so they run at the same time as it
        instead of one after another before it -- that used to add the length of three model calls to every run.
        They reuse core.py / extract_generic.py's deterministic-first functions (see CLAUDE.md)."""
        # raw_text, not text: the running header ("Effective: 05/01/2026") is stripped from the cleaned text.
        first_pages_text = doc.pages[0].raw_text + (doc.pages[1].raw_text if len(doc.pages) > 1 else "")
        metadata = core.extract_metadata(
            first_pages_text, doc.full_text, sections_for_metadata, payer_id, lob, doc.sha256, pdf_path,
            detected.template,
        )

        drug_info = infer_drug_info(doc.full_text, drug_slug)
        # The brand name is the file slug. The LLM returned the generic ("omalizumab") for Xolair.
        brand = drug_slug.replace("_", " ").title()
        if brand.lower() in doc.full_text.lower():
            drug_info["drug_name"] = brand

        # Every kept administrative chunk, including the first-page preamble (place of service, self-administration).
        routing_text = "\n\n".join(
            c.text for c in kept
            if c.label in ("preamble", "drug_details", "special_instructions", "hospital_outpatient_criteria")
        ) or doc.full_text[:6000]
        gate = extract_gate_generic(routing_text)
        place_of_service = field_extractors.parse_place_of_service(doc.full_text[:3000])
        if place_of_service:
            gate["place_of_service"] = place_of_service
        notes: list[str] = []
        ptok = ctok = 0
        if rounds > 0:
            routing_out = agent.refine_routing(routing_text, gate, MODEL, budget)
            gate = routing_out.raw
            ptok, ctok = routing_out.prompt_tokens, routing_out.completion_tokens
            notes = routing_out.notes + [f"UNRESOLVED {u}" for u in routing_out.unresolved]

        codes_present = detected.template.get("codes_present", {})
        hcpcs = []
        if codes_present.get("hcpcs"):
            codes_text = sections_for_metadata.get("drug_details") or sections_for_metadata.get("codes") or doc.full_text[:3000]
            hcpcs = extract_hcpcs_cpt_generic(codes_text).get("hcpcs_codes", [])
        return metadata, drug_info, gate, notes, hcpcs, ptok, ctok

    # --- indications (the v2 extraction + check-and-repair loop) and the envelope, concurrently ---
    with ThreadPoolExecutor(max_workers=2) as pool:
        envelope_future = pool.submit(build_envelope)
        doc_future = pool.submit(orchestrate.extract_document, pdf_path, payer_id, MODEL,
                                 agent_rounds=rounds, budget=budget)
        doc_result = doc_future.result()
        metadata, drug_info, gate, routing_notes_from_agent, hcpcs_codes, r_ptok, r_ctok = envelope_future.result()
    total_prompt_tokens += doc_result.total_prompt_tokens + r_ptok
    total_completion_tokens += doc_result.total_completion_tokens + r_ctok

    indications = []
    auto_flags = [f"DOCUMENT: {msg}" for msg in doc_result.document_issues]
    for ind in doc_result.indications:
        indications.append(ind.raw | {"indication_id": ind.indication_id})
        for gi in ind.grounding_issues:
            auto_flags.append(f"{ind.indication_id}.{gi.criterion_id}: {gi.message}")
        for pi in ind.profile_issues:
            msg = pi.message if hasattr(pi, "message") else str(pi)
            auto_flags.append(f"{ind.indication_id}: {msg}")
        for u in ind.agent_unresolved:
            auto_flags.append(f"{ind.indication_id}: UNRESOLVED after review: {u}")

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
            "notes": [f"Generated by pipeline-v2 ({MODEL}) on {date.today()}. NOT human-reviewed yet."]
            + routing_notes_from_agent,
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
    print(f"agent rounds<={rounds}; run cost so far counted by budget tracker: ${budget.spent:.4f}")
    print(f"wall-clock time: {time.monotonic() - t_start:.0f}s")
    print(llm_client.stats_report())


if __name__ == "__main__":
    main()
