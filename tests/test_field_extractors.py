from pipeline.field_extractors import (
    extract_icd10_codes,
    find_all_durations,
    needs_duration_fill,
    needs_icd10_fill,
    parse_duration,
)


def test_extract_icd10_codes_simple_range():
    text = "ICD-10: M45.0-M45.9, M48.8X1-M48.8X9"
    codes = extract_icd10_codes(text)
    assert codes == ["M45.0-M45.9", "M48.8X1-M48.8X9"]


def test_extract_icd10_codes_wildcard_notation():
    text = "ICD-10: (X=0-9) M05.XXX, M06.0XX, M06.2XX, M06.3XX, M06.8XX, M06.9"
    codes = extract_icd10_codes(text)
    assert "M05.XXX" in codes
    assert "M06.9" in codes


def test_extract_icd10_codes_single_code():
    assert extract_icd10_codes("ICD-10: M08.09") == ["M08.09"]


def test_extract_icd10_codes_no_label_returns_empty():
    assert extract_icd10_codes("No codes mentioned here at all.") == []


def test_extract_icd10_codes_deduplicates():
    text = "ICD-10: M45.0-M45.9\nSome other text\nICD-10: M45.0-M45.9"
    assert extract_icd10_codes(text) == ["M45.0-M45.9"]


def test_parse_duration_one_year():
    result = parse_duration("Coverage Period: one year")
    assert result == {"auth_duration_unit": "months", "auth_duration_months": 12}


def test_parse_duration_weeks():
    result = parse_duration("Coverage Period: Initial: 24 weeks")
    assert result == {"auth_duration_unit": "weeks", "auth_duration_weeks": 24}


def test_parse_duration_months():
    result = parse_duration("Covered Doses: approved for 3 months")
    assert result == {"auth_duration_unit": "months", "auth_duration_months": 3}


def test_parse_duration_dose_count():
    result = parse_duration("Covered Doses: 4 doses")
    assert result == {"auth_duration_unit": "dose_count", "auth_duration_doses": 4}


def test_parse_duration_plan_year():
    result = parse_duration("Approval Duration: plan year duration or as deemed appropriate")
    assert result == {"auth_duration_unit": "plan_year", "auth_duration_months": None}


def test_parse_duration_unparseable_returns_none():
    assert parse_duration("Nothing about duration in this text.") is None


def test_parse_duration_does_not_mistake_dosing_cadence_for_duration():
    # "every N weeks" is dosing frequency, not an authorization period --
    # must not be parsed as a 4-week duration.
    result = parse_duration("Covered Doses: Not to exceed 300 mg given as a subcutaneous injection every 4 weeks")
    assert result is None


def test_parse_duration_per_cadence_also_excluded():
    result = parse_duration("Covered Doses: 2 mg/kg per 8 weeks maximum")
    assert result is None


def test_extract_icd10_codes_multiline_block():
    text = "ICD-10: J30.5, L27.2,\nT78.00XA, T78.01XA,\nZ91.010, Z91.011"
    codes = extract_icd10_codes(text)
    assert "T78.00XA" in codes
    assert "Z91.010" in codes


def test_extract_icd10_codes_stops_at_blank_line():
    text = "ICD-10: M45.0-M45.9\n\nSome unrelated later section mentioning M08.09"
    codes = extract_icd10_codes(text)
    assert codes == ["M45.0-M45.9"]


def test_find_all_durations_one_per_phase():
    text = (
        "Initial\nCoverage Period: 24 weeks\n"
        "Reauthorization\nCoverage Period: one year"
    )
    found = find_all_durations(text)
    assert found == [
        {"auth_duration_unit": "weeks", "auth_duration_weeks": 24},
        {"auth_duration_unit": "months", "auth_duration_months": 12},
    ]


def test_find_all_durations_empty_when_no_labels():
    assert find_all_durations("Nothing about duration here.") == []


def test_needs_icd10_fill_true_when_empty_and_label_present():
    assert needs_icd10_fill({"icd10_codes": []}, "ICD-10: M45.0-M45.9") is True


def test_needs_icd10_fill_false_when_already_populated():
    assert needs_icd10_fill({"icd10_codes": ["M45.0"]}, "ICD-10: M45.0-M45.9") is False


def test_needs_icd10_fill_false_when_no_label_in_text():
    assert needs_icd10_fill({"icd10_codes": []}, "No codes here.") is False


def test_needs_duration_fill_true_when_all_duration_fields_none():
    cs = {"auth_duration_months": None, "auth_duration_doses": None,
          "auth_duration_weeks": None, "auth_duration_unit": None}
    assert needs_duration_fill(cs) is True


def test_needs_duration_fill_false_when_months_set():
    cs = {"auth_duration_months": 12, "auth_duration_doses": None,
          "auth_duration_weeks": None, "auth_duration_unit": "months"}
    assert needs_duration_fill(cs) is False
