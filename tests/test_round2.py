"""Tests for the second round of pipeline fixes (no API, no cost)."""
import copy

from pipeline import extract, field_extractors, llm_client, normalize, orchestrate
from pipeline.payer_profile import detect_template, load_profile
from pipeline import ingest
from pathlib import Path

XOLAIR = str(Path(__file__).resolve().parent.parent / "drug-payer_policies" / "Blue-Shield" / "xolair_blueshield.pdf")


def crit(cid, desc, params=None, ctype="other", crit_level="critical"):
    return {"node_type": "criterion", "criterion_id": cid, "criterion_type": ctype, "description": desc,
            "criticality": crit_level, "parameters": params or {}}


def raw_with(*criteria):
    return {"criteria_sets": [{"root": {"node_type": "group", "operator": "ALL", "label": "x",
                                        "children": list(criteria)}}]}


def test_parameter_keys_are_canonical_and_empty_values_dropped():
    raw = raw_with(
        crit("age", "18+", {"age_minimum_years": 18}, "age_requirement"),
        crit("excl", "no combo", {"excludes_combination_with_examples": ["Dupixent"], "examples": []}, "combination_exclusion"),
        crit("presc", "specialist", {"specialties": ["allergist"]}, "prescriber_specialty"),
    )
    normalize.normalize_raw(raw)
    kids = raw["criteria_sets"][0]["root"]["children"]
    assert kids[0]["parameters"] == {"age_years_min": 18}
    assert kids[1]["parameters"] == {"examples": ["Dupixent"]}
    assert kids[2]["parameters"] == {"accepted_specialties": ["allergist"]}


def test_drug_name_typo_is_repaired_but_real_names_are_not():
    raw = raw_with(crit("c", "not with Duppixent or Rhapsido", {"examples": ["Duppixent", "Rhapsido", "Zzzzzimab"]}))
    notes = normalize.normalize_raw(raw)
    c = raw["criteria_sets"][0]["root"]["children"][0]
    assert c["parameters"]["examples"] == ["Dupixent", "Rhapsido", "Zzzzzimab"]
    assert "Dupixent" in c["description"] and "Duppixent" not in c["description"]
    assert any("typo" in n for n in notes)


def test_criticality_is_critical_unless_the_sentence_is_hedged():
    raw = raw_with(
        crit("a", "Being used as add-on maintenance therapy", crit_level="supporting"),
        crit("b", "Preferably prescribed by a specialist", crit_level="critical"),
    )
    normalize.normalize_raw(raw)
    a, b = raw["criteria_sets"][0]["root"]["children"]
    assert a["criticality"] == "critical"
    assert b["criticality"] == "supporting"


def test_nested_criteria_are_normalized():
    inner = {"node_type": "group", "operator": "ANY", "label": "one of", "children": [
        crit("x", "ED visit", crit_level="supporting")]}
    raw = raw_with(inner)
    normalize.normalize_raw(raw)
    assert inner["children"][0]["criticality"] == "critical"


def test_indication_slug_is_stable_and_clean():
    s = normalize.slugify_indication
    assert s("Allergic Asthma, moderate to severe persistent") == "allergic_asthma"
    assert s("Chronic Spontaneous Urticaria (CSU)") == "chronic_spontaneous_urticaria"
    assert s("Immunoglobulin E (IgE)-Mediated Food Allergy") == "immunoglobulin_e_mediated_food_allergy"
    assert s("Allergic Asthma, moderate to severe persistent") == s("Allergic Asthma, moderate to severe persistent")


def test_discovery_ignores_model_slug_and_dedupes(monkeypatch):
    fake = {"indications": [
        {"indication_id": "model_made_up", "indication_name": "Asthma, severe", "heading_quote": "Asthma"},
        {"indication_id": "other", "indication_name": "Asthma, mild", "heading_quote": "Asthma"}]}
    monkeypatch.setattr(llm_client, "call_json", lambda *a, **k: (
        fake, llm_client.LLMResult(content="", model="m", prompt_tokens=1, completion_tokens=1, finish_reason="stop")))
    found, _ = extract.discover_indications("some text", model="m")
    assert [d.indication_id for d in found] == ["asthma", "asthma_2"]


def test_place_of_service_list_is_parsed_exactly():
    text = "Header\nPlace of Service\nHome Infusion\nOffice Administration\nSelf-Administration (may be covered by your Pharmacy Benefit)\n \nDrug Details\n"
    assert field_extractors.parse_place_of_service(text) == [
        "Home Infusion", "Office Administration", "Self-Administration (may be covered by your Pharmacy Benefit)"]
    assert field_extractors.parse_place_of_service("no label here") == []


def test_place_of_service_on_real_xolair_policy():
    doc = ingest.extract_pages(XOLAIR)
    items = field_extractors.parse_place_of_service(doc.full_text[:3000])
    assert "Home Infusion" in items and any(i.startswith("Self-Administration") for i in items)


def test_prompt_has_parameter_rules_and_worked_example():
    doc = ingest.extract_pages(XOLAIR)
    detected = detect_template(load_profile("blue_shield"), doc.full_text)
    prompt = extract.build_criteria_prompt(detected)
    assert "age_years_min" in prompt and "required_regimens" in prompt
    assert "WORKED EXAMPLE" in prompt
    assert prompt.index("PARAMETER AND FIELD RULES") < prompt.index("Payer rules for THIS document")


def test_gate_prompt_has_a_field_for_every_routing_fact():
    import extract_generic
    for field in ("self_administration_note", "preferred_site_of_service", "billing_requirements",
                  "site_of_care_applies_when", "unlisted_conditions_rule"):
        assert field in extract_generic.GATE_SYSTEM


def test_default_reasoning_effort_is_medium():
    assert llm_client.REASONING_EFFORT == "medium"


def test_count_criteria():
    assert normalize.count_criteria(raw_with(crit("a", "x"), crit("b", "y"))) == 2


def test_gap_repair_that_loses_criteria_is_rejected(monkeypatch):
    from tests.test_orchestrate_flow import FakeLLM, _repaired, PDF
    full = _repaired()
    shrunk = copy.deepcopy(full)
    shrunk["criteria_sets"][0]["root"]["children"].pop(0)

    class Fake(FakeLLM):
        def call_json(self, system, user, model, max_tokens=4096, context="", retries=2):
            if context == "gap_check":
                self.contexts.append(context)
                res = llm_client.LLMResult(content="", model=model, prompt_tokens=1, completion_tokens=1, finish_reason="stop")
                return {"missing_requirements": [{"quote": "or contraindication", "why_missing": "dropped"}]}, res
            if context == "repair":
                self.contexts.append(context)
                res = llm_client.LLMResult(content="", model=model, prompt_tokens=1, completion_tokens=1, finish_reason="stop")
                return copy.deepcopy(shrunk), res
            return super().call_json(system, user, model, max_tokens, context, retries)

    fake = Fake(extraction=full)
    monkeypatch.setattr(llm_client, "call_json", fake.call_json)
    result = orchestrate.extract_document(PDF, "blue_shield", model="fake", gap_check=True, max_workers=1,
                                          agent_rounds=0)
    ind = result.indications[0]
    assert "repair" in fake.contexts
    assert any("gap repair rejected" in n for n in ind.auto_filled)
    assert normalize.count_criteria(ind.raw) == normalize.count_criteria(full)
