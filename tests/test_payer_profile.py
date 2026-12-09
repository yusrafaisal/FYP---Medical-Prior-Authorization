import pytest

from pipeline import payer_profile


def test_load_profile_all_four_payers_parse():
    for payer_id in ["uhc", "humana", "cigna", "blue_shield"]:
        profile = payer_profile.load_profile(payer_id)
        assert profile["payer_id"] == payer_id
        assert profile["templates"], f"{payer_id} profile has no templates"


def test_load_profile_missing_payer_raises():
    with pytest.raises(payer_profile.ProfileError):
        payer_profile.load_profile("not_a_real_payer")


def test_detect_template_uhc_medical_benefit():
    profile = payer_profile.load_profile("uhc")
    text = "... Coverage Rationale ... Applicable Codes ..."
    detected = payer_profile.detect_template(profile, text)
    assert detected.template_id == "uhc_medical_benefit_v1"


def test_detect_template_uhc_pharmacy_program():
    profile = payer_profile.load_profile("uhc")
    text = "1. Background: ... 2. Coverage Criteria: ..."
    detected = payer_profile.detect_template(profile, text)
    assert detected.template_id == "uhc_pharmacy_program_v1"


def test_detect_template_no_match_raises():
    profile = payer_profile.load_profile("uhc")
    with pytest.raises(payer_profile.TemplateDetectionError):
        payer_profile.detect_template(profile, "totally unrelated text with no headings")


def test_detect_template_ambiguous_raises():
    profile = payer_profile.load_profile("uhc")
    text = "Coverage Rationale ... Applicable Codes ... 1. Background: ... 2. Coverage Criteria: ..."
    with pytest.raises(payer_profile.TemplateDetectionError):
        payer_profile.detect_template(profile, text)


def test_detect_line_of_business_blue_shield_medicaid():
    profile = payer_profile.load_profile("blue_shield")
    template = profile["templates"][0]
    text = "Promise Health Plan ... Meets medical necessity if all the following are met"
    detected = payer_profile.detect_template(profile, text)
    assert detected.line_of_business == "promise_health_plan"


def test_detect_line_of_business_blue_shield_commercial():
    profile = payer_profile.load_profile("blue_shield")
    text = "Commercial Medical Benefit Drug Policy ... Health and Safety Code section 1367.21"
    detected = payer_profile.detect_template(profile, text)
    assert detected.line_of_business == "commercial"


def test_detect_line_of_business_unknown_returns_none():
    profile = payer_profile.load_profile("blue_shield")
    text = "Medical Benefit Drug Policy ... Meets medical necessity if all the following are met"
    detected = payer_profile.detect_template(profile, text)
    assert detected.line_of_business is None
