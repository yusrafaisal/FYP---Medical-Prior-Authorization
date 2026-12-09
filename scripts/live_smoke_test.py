"""Manual, API-key-required smoke test of the v2 extraction integration.

NOT a pytest test: it costs real tokens, so it only runs when invoked
directly. Usage:

    py -3 scripts/live_smoke_test.py

Runs discover_indications + extract_criteria_for_indication on one short
document (Ebglyss/UHC) using gpt-4o-mini, prints token usage/cost, and
validates the result against the new pydantic schema + payer-profile
validators.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import chunker, extract, ingest, payer_profile, validators
from pipeline.schema import Indication

MODEL = "gpt-5-mini"
# gpt-5-mini list pricing as of this writing: $0.25 / 1M input tokens, $2.00 / 1M output tokens.
PRICE_PER_1M_INPUT = 0.25
PRICE_PER_1M_OUTPUT = 2.00

PDF_PATH = "drug-payer_policies/UHC/ebglyss_uhc.pdf"
PAYER_ID = "uhc"


def cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * PRICE_PER_1M_INPUT + (completion_tokens / 1_000_000) * PRICE_PER_1M_OUTPUT


def main():
    total_prompt_tokens = 0
    total_completion_tokens = 0

    doc = ingest.extract_pages(PDF_PATH)
    profile = payer_profile.load_profile(PAYER_ID)
    detected = payer_profile.detect_template(profile, doc.full_text)
    print(f"Document: {PDF_PATH}")
    print(f"Detected template: {detected.template_id} (line_of_business={detected.line_of_business})")

    chunks = chunker.chunk_by_headings(doc, detected.template["section_map"])
    kept = chunker.kept_chunks(chunks)
    coverage_chunk = next(c for c in kept if c.label == "coverage_criteria")
    print(f"coverage_criteria chunk: {coverage_chunk.start}-{coverage_chunk.end}, pages={coverage_chunk.pages}")

    print("\n--- discover_indications ---")
    discovered, disc_result = extract.discover_indications(coverage_chunk.text, model=MODEL)
    total_prompt_tokens += disc_result.prompt_tokens
    total_completion_tokens += disc_result.completion_tokens
    for d in discovered:
        print(f"  {d.indication_id}: {d.indication_name!r} (quote: {d.heading_quote!r})")
    print(f"  tokens: prompt={disc_result.prompt_tokens} completion={disc_result.completion_tokens}")

    for d in discovered:
        print(f"\n--- extract_criteria_for_indication: {d.indication_name} ---")
        raw, issues, result = extract.extract_criteria_for_indication(
            doc, coverage_chunk, detected, d.indication_name, model=MODEL,
        )
        total_prompt_tokens += result.prompt_tokens
        total_completion_tokens += result.completion_tokens
        print(f"  tokens: prompt={result.prompt_tokens} completion={result.completion_tokens}")

        if issues:
            print(f"  GROUNDING ISSUES ({len(issues)}):")
            for i in issues:
                print(f"    - {i.criterion_id}: {i.message} (quote={i.quote!r})")
        else:
            print("  grounding: all source_quotes located verbatim in source text")

        try:
            indication = Indication(indication_id=d.indication_id, **raw)
        except Exception as e:
            print(f"  SCHEMA VALIDATION FAILED: {e}")
            continue
        print(f"  schema: OK ({len(indication.criteria_sets)} criteria_set(s))")

        profile_issues = validators.validate_indication(indication, detected)
        if profile_issues:
            print(f"  PAYER-PROFILE ISSUES ({len(profile_issues)}):")
            for pi in profile_issues:
                print(f"    - {pi.severity}: {pi.message}")
        else:
            print("  payer-profile validation: no issues")

        print(f"  --- extracted criteria_sets (raw) ---")
        import json
        print(json.dumps(raw["criteria_sets"], indent=2)[:3000])

    print(f"\n=== TOTAL: prompt={total_prompt_tokens} completion={total_completion_tokens} "
          f"tokens, est. cost=${cost(total_prompt_tokens, total_completion_tokens):.5f} ===")


if __name__ == "__main__":
    main()
