"""Tests for pipeline/examples.py and the speed settings in pipeline/llm_client.py. No model calls."""
import json
import shutil
from pathlib import Path

import pytest

from pipeline import examples, extract, llm_client
from pipeline.payer_profile import DetectedTemplate
from pipeline.schema import Indication

SAMPLES = Path(__file__).resolve().parent.parent / "rule_records" / "sample_rule_records"

ASTHMA_TEXT = """Asthma
Initial: Patient has moderate to severe persistent asthma with an eosinophilic phenotype; blood eosinophil count of 150 cells/mcL;
at least 3 consecutive months of combination therapy with an inhaled corticosteroid; two or more asthma exacerbations in the
previous year; prescribed by or in consultation with an allergist, immunologist or pulmonologist.
Approve up to a maximum dose of 375 mg subcutaneously every 2 weeks."""

RA_TEXT = """Rheumatoid Arthritis (RA)
Initial: Prescribed by or in consultation with a rheumatologist. Inadequate response, intolerable side effect, or
contraindication to methotrexate. Not used in combination with other targeted immunomodulators (e.g., anti-TNFs,
interleukin inhibitors, JAK inhibitors). Inadequate response with preferred infliximab (Avsola, Inflectra or Renflexis).
Covered Doses: Not to exceed 2 mg/kg intravenously at weeks 0 and 4, then every 8 weeks."""


def _detected():
    template = {"template_id": "t", "tier_vocabulary": ["proven", "medically_necessary"], "phase_vocabulary": ["initial", "continuation"],
                "duration_convention": None, "special_logic": []}
    return DetectedTemplate(payer_id="x", template_id="t", template=template)


def test_samples_load_every_indication():
    ex = examples.load_examples(SAMPLES)
    assert len(ex) >= 14                       # xolair 4 + simponi 4 + cimzia 6
    assert {e.source_file for e in ex} >= {"xolair__cigna__commercial.json", "simponi_aria__bsca__medicaid.json",
                                            "cimzia__uhc__commercial.json"}
    assert all(e.approx_tokens > 50 and e.n_criteria > 0 for e in ex)


def test_converted_examples_match_the_extraction_shape():
    for e in examples.load_examples(SAMPLES):
        conv = json.loads(e.json_text)
        # shape the extraction prompt asks for
        assert conv["coverage_status"] == "addressed" and conv["icd10_codes"] == []
        for cs in conv["criteria_sets"]:
            assert cs["tier"] == "<allowed tier>"             # never teach a tier name from another payer
            assert cs["therapy_phase"].startswith("<")
            assert cs["auth_duration_months"] is None          # duration comes from the text / deterministic step
        text = e.json_text
        assert '"source"' not in text and "chart_fact_key" not in text and "documentation_examples" not in text
        assert '"source_quote"' in text
        # the converted example is itself valid for the pydantic model the pipeline validates with
        Indication(indication_id="x", **conv)


def test_selection_prefers_the_closest_indication():
    top_asthma = examples.select_examples(ASTHMA_TEXT, directory=SAMPLES)[0]
    assert "asthma" in top_asthma.indication_name.lower()
    top_ra = examples.select_examples(RA_TEXT, directory=SAMPLES)[0]
    assert "rheumatoid" in top_ra.indication_name.lower()


def test_second_example_comes_from_a_different_record():
    chosen = examples.select_examples(RA_TEXT, directory=SAMPLES)
    assert 1 <= len(chosen) <= examples.MAX_EXAMPLES
    assert len({e.source_file for e in chosen}) == len(chosen)


def test_selection_is_deterministic():
    a = [(e.source_file, e.indication_id) for e in examples.select_examples(RA_TEXT, directory=SAMPLES)]
    b = [(e.source_file, e.indication_id) for e in examples.select_examples(RA_TEXT, directory=SAMPLES)]
    assert a == b


def test_leave_one_out_skips_a_sample_built_from_the_same_pdf():
    xolair = json.loads((SAMPLES / "xolair__cigna__commercial.json").read_text(encoding="utf-8"))
    sha = xolair["policy_source"]["document_sha256"]
    examples.load_examples(SAMPLES)  # fills the file -> sha table
    chosen = examples.select_examples(ASTHMA_TEXT, exclude_sha256=sha, directory=SAMPLES)
    assert chosen and all(e.source_file != "xolair__cigna__commercial.json" for e in chosen)
    assert any(e.source_file == "xolair__cigna__commercial.json"
               for e in examples.select_examples(ASTHMA_TEXT, directory=SAMPLES))


def test_token_budget_is_respected():
    chosen = examples.select_examples(RA_TEXT, token_budget=1500, directory=SAMPLES)
    assert sum(e.approx_tokens for e in chosen) <= 1500
    assert examples.select_examples(RA_TEXT, token_budget=10, directory=SAMPLES) == []


def test_switch_off_with_environment(monkeypatch):
    monkeypatch.setenv("USE_EXAMPLES", "0")
    assert examples.select_examples(RA_TEXT, directory=SAMPLES) == []
    assert examples.build_examples_block(RA_TEXT) == ""


def test_missing_or_empty_folder_gives_no_examples(tmp_path):
    assert examples.select_examples(RA_TEXT, directory=tmp_path / "nope") == []
    assert examples.select_examples(RA_TEXT, directory=tmp_path) == []


def test_new_sample_is_picked_up_without_restart(tmp_path):
    assert examples.load_examples(tmp_path) == []
    shutil.copy(SAMPLES / "xolair__cigna__commercial.json", tmp_path / "later.json")
    assert len(examples.load_examples(tmp_path)) == 4


def test_prompt_contains_real_examples_not_the_invented_one(monkeypatch):
    monkeypatch.setenv("SAMPLE_RECORDS_DIR", str(SAMPLES))
    p = extract.build_criteria_prompt(_detected(), RA_TEXT)
    assert "REFERENCE EXAMPLE 1" in p and "WORKED EXAMPLE" not in p
    assert "<allowed tier>" in p


def test_prompt_falls_back_to_invented_example_without_samples(monkeypatch, tmp_path):
    monkeypatch.setenv("SAMPLE_RECORDS_DIR", str(tmp_path))
    p = extract.build_criteria_prompt(_detected(), RA_TEXT)
    assert "WORKED EXAMPLE" in p and "REFERENCE EXAMPLE" not in p
    assert "WORKED EXAMPLE" in extract.build_criteria_prompt(_detected())   # no source text -> old behaviour


def test_prompt_without_source_text_is_unchanged_in_shape():
    assert "WORKED EXAMPLE" in extract.build_criteria_prompt(_detected())


# ---- speed settings -------------------------------------------------------------------------------------
def test_effort_defaults_and_overrides(monkeypatch):
    for k in ("LLM_FAST", "LLM_REASONING_EFFORT", "LLM_EFFORT_AGENT_VERIFY", "LLM_EFFORT_DISCOVER_INDICATIONS"):
        monkeypatch.delenv(k, raising=False)
    assert llm_client.effort_for("discover_indications") == "low"
    assert llm_client.effort_for("extract_criteria_for_indication[Asthma]") == llm_client.REASONING_EFFORT
    monkeypatch.setenv("LLM_EFFORT_AGENT_VERIFY", "high")
    assert llm_client.effort_for("agent_verify") == "high"
    monkeypatch.setenv("LLM_FAST", "1")
    assert llm_client.effort_for("agent_fix") == "low"
    assert llm_client.effort_for("agent_verify") == "high"   # an explicit per-stage setting still wins


def test_stats_report_lists_stages():
    llm_client.reset_stats()
    llm_client._record("agent_verify", 12.5, 1000, 200)
    llm_client._record("agent_verify", 7.5, 500, 100)
    report = llm_client.stats_report()
    assert "agent_verify" in report and "calls=2" in report and "total=   20.0s" in report
    llm_client.reset_stats()
