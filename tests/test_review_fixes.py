"""Regression tests for the defects found in the Blue Shield record review
(Cimzia, Orencia, Simponi Aria, Tezspire, Xolair). Each test names the bug it
locks in. The real-PDF tests need no API key: they only exercise the
deterministic parts of the pipeline (ingest, chunking, slicing, regex fills,
structure validators)."""
from pathlib import Path

import pymupdf as fitz
import pytest

from pipeline import chunker, extract, field_extractors, ingest, orchestrate, payer_profile, validators
from pipeline.schema import Indication

BS_DIR = Path(__file__).resolve().parent.parent / "drug-payer_policies" / "Blue-Shield"


# ---------------------------------------------------------------- ingest ---

def _pdf_with_headers(tmp_path, bodies):
    doc = fitz.open()
    for i, body in enumerate(bodies, start=1):
        page = doc.new_page()
        page.insert_text((72, 40), "omalizumab (Xolair)")
        page.insert_text((72, 54), f"Effective: 05/01/2026 Page {i} of {len(bodies)}")
        y = 100
        for line in body.split("\n"):
            page.insert_text((72, y), line)
            y += 14
    path = tmp_path / "hdr.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def test_running_header_is_removed_between_label_and_value(tmp_path):
    # Xolair mastocytosis: "Coverage Period:" ends one page, "Yearly" starts the next.
    pdf = _pdf_with_headers(tmp_path, [
        "intro one", "Coverage Period:", "Yearly\nICD-10: C94.30", "more", "end",
    ])
    d = ingest.extract_pages(pdf)
    assert "omalizumab (Xolair)" not in d.pages[2].text
    assert "Effective: 05/01/2026" not in d.pages[2].text
    entries = field_extractors.find_phase_durations(d.full_text)
    assert entries and entries[0]["duration"] == {"auth_duration_unit": "months", "auth_duration_months": 12}


def test_page_one_and_raw_text_keep_the_header(tmp_path):
    pdf = _pdf_with_headers(tmp_path, ["a", "b", "c", "d"])
    d = ingest.extract_pages(pdf)
    assert "omalizumab (Xolair)" in d.pages[0].text            # title stays
    assert "Effective: 05/01/2026" in d.pages[3].raw_text      # metadata can still read it


def test_short_documents_are_not_stripped(tmp_path):
    pdf = _pdf_with_headers(tmp_path, ["a", "b"])
    d = ingest.extract_pages(pdf)
    assert "omalizumab (Xolair)" in d.pages[1].text


# ------------------------------------------------------------- durations ---

def test_two_phase_coverage_period_fills_both_phases():
    # Tezspire: "Initial: one year / Reauthorization: one year" produced only ONE value.
    e = field_extractors.find_phase_durations("Coverage Period: \nInitial: one year\nReauthorization: one year\nICD-10:")
    assert [x["phase"] for x in e] == ["initial", "continuation"]


def test_weeks_initial_year_reauth():
    e = field_extractors.find_phase_durations("Coverage Period: \nInitial: 24 weeks \nReauthorization: one year\nICD-10:")
    assert e[0]["duration"]["auth_duration_weeks"] == 24
    assert e[1]["duration"]["auth_duration_months"] == 12


def test_dose_range_cadence_is_not_a_duration():
    # Xolair: "every 2 or 4 weeks" was read as a 4-week authorization.
    assert field_extractors.parse_duration(
        "Covered Doses: 75 to 375 mg given as a subcutaneous injection every 2 or 4 weeks") is None
    assert field_extractors.parse_duration("Covered Doses: 150 mg every 2 to 4 weeks") is None


def test_fill_overrides_wrong_model_duration_by_phase():
    text = "Coverage Period: \nInitial: one year\nReauthorization: one year\nICD-10: J45.40"
    raw = {"icd10_codes": ["J45.40"], "criteria_sets": [
        {"therapy_phase": "initial", "auth_duration_months": 12, "auth_duration_unit": "months"},
        {"therapy_phase": "continuation", "auth_duration_months": 1, "auth_duration_unit": "plan_year"},
    ]}
    orchestrate.fill_deterministic_fields(orchestrate.IndicationSlice(0, text), raw, {"duration_convention": "explicit_months"})
    assert raw["criteria_sets"][1]["auth_duration_months"] == 12
    assert raw["criteria_sets"][1]["auth_duration_unit"] == "months"


def test_fill_does_not_guess_when_phases_are_ambiguous():
    text = "Coverage Period: \nPhase A: one year\nPhase B: 6 months\nICD-10:"
    raw = {"icd10_codes": [], "criteria_sets": [{"therapy_phase": "initial"}]}
    orchestrate.fill_deterministic_fields(orchestrate.IndicationSlice(0, text), raw, {})
    assert raw["criteria_sets"][0].get("auth_duration_months") is None


# ---------------------------------------------------------------- quotes ---

def test_quote_spanning_a_line_break_is_found():
    chunk = "b. Intolerable GI adverse events after a trial of a prescription\nstrength NSAID in combination with a PPI"
    q = "Intolerable GI adverse events after a trial of a prescription strength NSAID in combination with a PPI"
    assert extract.locate_quote(chunk, q) == chunk.index("Intolerable")


def test_curly_apostrophe_and_case_tolerated():
    assert extract.locate_quote("Crohn’s Disease", "crohn's disease") == 0


def test_missing_quote_is_still_reported_missing():
    assert extract.locate_quote("some text", "completely different") == -1


def test_duplicate_criterion_ids_are_renamed():
    root = {"node_type": "group", "operator": "ALL", "children": [
        {"node_type": "criterion", "criterion_id": "x"}, {"node_type": "criterion", "criterion_id": "x"}]}
    extract.uniquify_criterion_ids(root)
    assert [c["criterion_id"] for c in root["children"]] == ["x", "x_2"]


# ------------------------------------------------------------ validators ---

def _leaf(cid, desc, ctype="step_therapy"):
    return {"node_type": "criterion", "criterion_id": cid, "criterion_type": ctype, "description": desc,
            "criticality": "critical", "parameters": {}}


def _indication(children, phase="initial", operator="ALL"):
    return Indication(indication_id="t", indication_name="T", coverage_status="addressed", criteria_sets=[
        {"tier": "medically_necessary", "therapy_phase": phase,
         "root": {"node_type": "group", "operator": operator, "children": children}}])


def test_flattened_one_of_is_detected():
    ind = _indication([_leaf("a", "NSAID trial"), _leaf("b", "GI events"), _leaf("c", "GI bleed")])
    issues = validators.validate_structure(ind, "3. Meets ONE of the following:\n a. x\n b. y", {})
    assert any(i.code == "one_of_flattened" for i in issues)


def test_proper_any_group_passes_one_of_check():
    any_group = {"node_type": "group", "operator": "ANY", "label": "one of", "children": [_leaf("a", "x"), _leaf("b", "y")]}
    ind = _indication([_leaf("p", "prescriber", "prescriber_specialty"), any_group])
    issues = validators.validate_structure(ind, "3. Meets ONE of the following:", {})
    assert not any(i.code == "one_of_flattened" for i in issues)


def test_banded_dosing_siblings_detected():
    ind = _indication([
        _leaf("d1", "100 mg for 10 kg to less than 20 kg", "dosing_per_fda_label"),
        _leaf("d2", "200 mg for 20 kg to less than 40 kg", "dosing_per_fda_label")])
    assert any(i.code == "banded_dosing_siblings" for i in validators.validate_structure(ind, "", {}))


def test_banded_dosing_detected_when_band_is_only_in_parameters():
    # Cimzia pJIA record: description has no kg, parameters.weight_range does.
    a = _leaf("d1", "100 mg initially and at Weeks 2 and 4, then 50 mg every other week", "dosing_per_fda_label")
    b = _leaf("d2", "200 mg initially and at Weeks 2 and 4, then 100 mg every other week", "dosing_per_fda_label")
    a["parameters"] = {"weight_range": "10 kg to less than 20 kg"}
    b["parameters"] = {"weight_range": "20 kg to less than 40 kg"}
    assert any(i.code == "banded_dosing_siblings" for i in validators.validate_structure(_indication([a, b]), "", {}))


def test_empty_group_detected():
    assert any(i.code == "empty_group" for i in validators.validate_structure(_indication([]), "", {}))


def test_missing_continuation_phase_detected_from_profile_keywords():
    ind = _indication([_leaf("a", "x")])
    tmpl = {"phase_detection": {"keywords": {"initial": ["Initial"], "continuation": ["Reauthorization"]}}}
    issues = validators.validate_structure(ind, "Initial\n1. x\nReauthorization\n1. y", tmpl)
    assert any(i.code == "missing_phase" for i in issues)


def test_condition_list_check_flags_missing_and_invented():
    msgs = validators.check_indication_coverage(["Severe Asthma", "Made Up Disease"],
                                                ["Severe Asthma", "Chronic Rhinosinusitis with Nasal Polyposis (CRSwNP)"])
    assert any("Chronic Rhinosinusitis" in m for m in msgs)
    assert any("Made Up Disease" in m for m in msgs)


def test_parse_listed_conditions_joins_wrapped_bullets():
    text = "Condition(s) listed in policy (see criteria)\n• Ankylosing Spondylitis (AS) or\nNon-Radiographic\n• Crohn’s Disease\nAny condition not listed"
    assert field_extractors.parse_listed_conditions(text, "Condition(s) listed in policy", "Any condition not listed") == [
        "Ankylosing Spondylitis (AS) or Non-Radiographic", "Crohn’s Disease"]


# ---------------------------------------------------------------- prompt ---

def test_prompt_carries_logic_rules_and_profile_special_logic():
    profile = payer_profile.load_profile("blue_shield")
    doc_text = "Medical Benefit Drug Policy Promise Health Plan"
    detected = payer_profile.detect_template(profile, doc_text)
    prompt = extract.build_criteria_prompt(detected)
    assert "ONE of the following" in prompt and "ANY group" in prompt
    assert "parameters.bands" in prompt
    assert "weight_based_dosing_table" in prompt      # profile detail used to be dropped
    assert "future_dated_criteria" in prompt


def test_heading_line_beats_same_words_inside_criteria_text():
    chunk = "Rheumatoid Arthritis\nMeets medical necessity...\nSee also rheumatoid arthritis guidance\n"
    assert orchestrate._locate_unique(chunk, "Rheumatoid Arthritis") == 0


# --------------------------------------------- real PDFs, no API needed ---

XOLAIR = ["Allergic Asthma, moderate to severe persistent", "Chronic Rhinosinusitis with Nasal Polyps",
          "Chronic Spontaneous Urticaria (CSU)", "Immunoglobulin E (IgE)-Mediated Food Allergy",
          "Immunotherapy-Related Pruritus", "Systemic Mastocytosis"]
TEZSPIRE = ["Severe Asthma", "Chronic Rhinosinusitis with Nasal Polyposis (CRSwNP)"]
CIMZIA = ["Ankylosing Spondylitis (AS) or Non-Radiographic Axial Spondyloarthritis (nr-axSpA)", "Crohn\u2019s Disease",
          "Plaque Psoriasis", "Polyarticular Juvenile Idiopathic Arthritis", "Psoriatic Arthritis", "Rheumatoid Arthritis"]
ORENCIA = ["Graft Versus Host Disease", "Polyarticular Juvenile Idiopathic Arthritis", "Psoriatic Arthritis",
           "Rheumatoid Arthritis"]


def _slices(pdf_name, names):
    doc = ingest.extract_pages(str(BS_DIR / pdf_name))
    det = payer_profile.detect_template(payer_profile.load_profile("blue_shield"), doc.full_text)
    cc = [c for c in chunker.kept_chunks(chunker.chunk_by_headings(doc, det.template["section_map"]))
          if c.label == "coverage_criteria"][0]
    disc = [extract.DiscoveredIndication(n.lower().replace(" ", "_"), n, n) for n in names]
    return doc, det, orchestrate.slice_by_indications(cc, disc), disc


def _fill(slice_, template, n_phases=2, phases=("initial", "continuation")):
    raw = {"icd10_codes": [], "criteria_sets": [{"therapy_phase": p} for p in phases[:n_phases]]}
    orchestrate.fill_deterministic_fields(slice_, raw, template)
    return raw


def test_xolair_mastocytosis_duration_found_across_page_break():
    _, det, sl, _ = _slices("xolair_blueshield.pdf", XOLAIR)
    raw = _fill(sl["systemic_mastocytosis"], det.template)
    assert all(cs["auth_duration_months"] == 12 for cs in raw["criteria_sets"])


def test_xolair_asthma_duration_is_a_year_not_four_weeks():
    _, det, sl, _ = _slices("xolair_blueshield.pdf", XOLAIR)
    for key in ("allergic_asthma,_moderate_to_severe_persistent", "chronic_rhinosinusitis_with_nasal_polyps"):
        raw = _fill(sl[key], det.template)
        assert [cs["auth_duration_months"] for cs in raw["criteria_sets"]] == [12, 12]
        assert all(cs.get("auth_duration_weeks") is None for cs in raw["criteria_sets"])


def test_xolair_csu_initial_six_months_reauth_one_year():
    _, det, sl, _ = _slices("xolair_blueshield.pdf", XOLAIR)
    raw = _fill(sl["chronic_spontaneous_urticaria_(csu)"], det.template)
    assert [cs["auth_duration_months"] for cs in raw["criteria_sets"]] == [6, 12]


def test_tezspire_asthma_reauth_is_one_year():
    _, det, sl, _ = _slices("tezspire_blueshield.pdf", TEZSPIRE)
    s = sl["severe_asthma"]
    raw = _fill(s, det.template)
    raw["criteria_sets"][1].update(auth_duration_months=1, auth_duration_unit="plan_year")  # the model's wrong output
    orchestrate.fill_deterministic_fields(s, raw, det.template)
    assert raw["criteria_sets"][1]["auth_duration_months"] == 12
    assert raw["criteria_sets"][1]["auth_duration_unit"] == "months"


def test_cimzia_plaque_psoriasis_24_weeks_then_one_year():
    _, det, sl, _ = _slices("cimizia-blueshield.pdf", CIMZIA)
    raw = _fill(sl["plaque_psoriasis"], det.template)
    a, b = raw["criteria_sets"]
    assert a["auth_duration_weeks"] == 24 and a["auth_duration_months"] is None
    assert b["auth_duration_months"] == 12


def test_orencia_gvhd_prophylaxis_one_month_treatment_one_year():
    _, det, sl, _ = _slices("orencia_blueshield.pdf", ORENCIA)
    raw = _fill(sl["graft_versus_host_disease"], det.template)
    assert [cs["auth_duration_months"] for cs in raw["criteria_sets"]] == [1, 12]


def test_every_blueshield_policy_lists_conditions_we_can_parse():
    for name in ("cimizia-blueshield.pdf", "orencia_blueshield.pdf", "simponia-aria_blueshield.pdf",
                 "tezspire_blueshield.pdf", "xolair_blueshield.pdf"):
        doc = ingest.extract_pages(str(BS_DIR / name))
        cfg = payer_profile.load_profile("blue_shield")["templates"][0]["conditions_list"]
        listed = field_extractors.parse_listed_conditions(doc.full_text, cfg["start_marker"], cfg["end_marker"])
        assert len(listed) >= 2, name
