"""End-to-end wiring test of orchestrate.extract_document on a REAL policy PDF
with a scripted fake LLM (no API key, no cost). It reproduces the flattened
"ONE of the following" tree the real model produced for Cimzia Ankylosing
Spondylitis, and checks that the free deterministic validators catch it, one
structure-repair round runs, the better tree is accepted, durations are filled
from the text, and the policy's own condition list is cross-checked."""
import copy
from pathlib import Path

from pipeline import llm_client, orchestrate

PDF = str(Path(__file__).resolve().parent.parent / "drug-payer_policies" / "Blue-Shield" / "cimizia-blueshield.pdf")
AS_NAME = "Ankylosing Spondylitis (AS) or Non-Radiographic Axial Spondyloarthritis (nr-axSpA)"


def _leaf(cid, desc, ctype, quote):
    return {"node_type": "criterion", "criterion_id": cid, "criterion_type": ctype, "description": desc,
            "criticality": "critical", "parameters": {}, "source_quote": quote}


FLATTENED = {
    "indication_name": AS_NAME, "coverage_status": "addressed", "icd10_codes": ["M99.99"],
    "prescriber_specialties_accepted": ["rheumatologist"],
    "criteria_sets": [
        {"tier": "medically_necessary", "therapy_phase": "initial", "auth_duration_months": None,
         "auth_duration_unit": None, "auth_duration_doses": None,
         "root": {"node_type": "group", "operator": "ALL", "label": "Initial", "children": [
             _leaf("prescriber", "Prescribed by or in consultation with a rheumatologist", "prescriber_specialty",
                   "Prescribed by or in consultation with a rheumatologist"),
             _leaf("nsaid_trial", "Inadequate response with a trial of any two-prescription strength NSAIDs", "other",
                   "Inadequate response with a trial of any two-prescription strength NSAIDs"),
             _leaf("nsaid_gi", "Intolerable GI adverse events after a trial of a prescription strength NSAID in combination with a PPI",
                   "other", "Intolerable GI adverse events after a trial of a prescription strength NSAID in combination with a PPI"),
             _leaf("gi_bleed", "Unable to take NSAIDs due to history of GI bleed", "other",
                   "Unable to take NSAIDs due to history of GI bleed"),
         ]}},
        {"tier": "medically_necessary", "therapy_phase": "continuation", "auth_duration_months": 12,
         "auth_duration_unit": "months", "auth_duration_doses": None,
         "root": {"node_type": "group", "operator": "ALL", "label": "Reauthorization", "children": [
             _leaf("response", "Patient is responding to therapy", "positive_clinical_response",
                   "Patient is responding to therapy")]}},
    ],
}


def _repaired():
    fixed = copy.deepcopy(FLATTENED)
    initial = fixed["criteria_sets"][0]["root"]["children"]
    options = initial[1:]
    fixed["criteria_sets"][0]["root"]["children"] = [initial[0], {
        "node_type": "group", "operator": "ANY", "label": "Meets ONE of the following", "children": options}]
    return fixed


class FakeLLM:
    def __init__(self, extraction=None):
        self.contexts = []
        self.extraction = extraction if extraction is not None else FLATTENED

    def call_json(self, system, user, model, max_tokens=4096, context="", retries=2):
        self.contexts.append(context)
        result = llm_client.LLMResult(content="", model=model, prompt_tokens=10, completion_tokens=5, finish_reason="stop")
        if context == "discover_indications":
            # Two indications, so the AS slice is bounded by the Crohn's heading.
            return {"indications": [
                {"indication_id": "ankylosing_spondylitis", "indication_name": AS_NAME, "heading_quote": AS_NAME},
                {"indication_id": "crohns_disease", "indication_name": "Crohn\u2019s Disease",
                 "heading_quote": "Crohn\u2019s Disease"}]}, result
        if context.startswith("extract_criteria_for_indication"):
            return copy.deepcopy(self.extraction), result
        if context == "gap_check":
            return {"missing_requirements": []}, result
        if context == "agent_verify":
            return {"defects": []}, result
        if context == "structure_repair":
            return _repaired(), result
        raise AssertionError(f"unexpected LLM call: {context}")


def test_flattened_one_of_is_caught_and_repaired(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm_client, "call_json", fake.call_json)

    result = orchestrate.extract_document(PDF, "blue_shield", model="fake", gap_check=True, max_workers=1)

    ind = result.indications[0]
    assert "structure_repair" in fake.contexts
    assert any("structure repair applied" in note for note in ind.auto_filled)

    initial = ind.raw["criteria_sets"][0]["root"]["children"]
    assert any(c.get("operator") == "ANY" for c in initial if c["node_type"] == "group")

    # grounded fields filled from the text, not trusted from the model
    assert ind.raw["icd10_codes"] == ["M45.0-M45.9", "M48.8X1-M48.8X9"]          # model said M99.99
    assert [cs["auth_duration_months"] for cs in ind.raw["criteria_sets"]] == [12, 12]

    # quotes that span a line break now resolve to a real page
    assert not [g for g in ind.grounding_issues if "not found" in g.message]

    # discovery found 2 of the 6 conditions the policy itself lists
    assert len([m for m in result.document_issues if "no indication was discovered" in m]) == 4

    # per-indication token totals include every call, not just the first
    own_calls = [c for c in fake.contexts if "Ankylosing" in c or c in ("gap_check", "structure_repair")]
    assert ind.prompt_tokens >= 30  # extract + gap_check + structure_repair, not just the first call


def test_correct_tree_gets_no_structure_errors(monkeypatch):
    fake = FakeLLM(extraction=_repaired())
    monkeypatch.setattr(llm_client, "call_json", fake.call_json)

    result = orchestrate.extract_document(PDF, "blue_shield", model="fake", gap_check=True, max_workers=1)

    as_result = result.indications[0]
    assert not [i for i in as_result.profile_issues if getattr(i, "code", "") in
                ("one_of_flattened", "empty_group", "banded_dosing_siblings", "missing_phase")]
    assert not any("structure repair applied" in note for note in as_result.auto_filled)
