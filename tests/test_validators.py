from pipeline.payer_profile import DetectedTemplate, load_profile
from pipeline.schema import CriteriaSet, CriterionNode, Indication
from pipeline.validators import has_errors, validate_criteria_set, validate_indication, validate_indication_codes


def _leaf():
    return CriterionNode(
        criterion_id="c1", criterion_type="diagnosis",
        description="x", criticality="critical",
    )


def _humana_detected():
    profile = load_profile("humana")
    template = profile["templates"][0]
    return DetectedTemplate(payer_id="humana", template_id=template["template_id"], template=template)


def _uhc_medical_benefit_detected():
    profile = load_profile("uhc")
    template = next(t for t in profile["templates"] if t["template_id"] == "uhc_medical_benefit_v1")
    return DetectedTemplate(payer_id="uhc", template_id=template["template_id"], template=template)


def test_humana_single_tier_rejects_proven():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(tier="proven", therapy_phase=None, root=_leaf())
    issues = validate_criteria_set(ind, cs, _humana_detected().template)
    assert has_errors(issues)


def test_humana_single_tier_accepts_medically_necessary():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(tier="medically_necessary", therapy_phase=None, root=_leaf())
    issues = validate_criteria_set(ind, cs, _humana_detected().template)
    assert not has_errors(issues)


def test_humana_no_phase_rejects_initial():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(tier="medically_necessary", therapy_phase="initial", root=_leaf())
    issues = validate_criteria_set(ind, cs, _humana_detected().template)
    assert has_errors(issues)


def test_humana_plan_year_with_months_set_rejected():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(
        tier="medically_necessary", therapy_phase=None,
        auth_duration_unit="plan_year", auth_duration_months=12,
        root=_leaf(),
    )
    issues = validate_criteria_set(ind, cs, _humana_detected().template)
    assert has_errors(issues)


def test_humana_plan_year_with_null_months_accepted():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(
        tier="medically_necessary", therapy_phase=None,
        auth_duration_unit="plan_year", auth_duration_months=None,
        root=_leaf(),
    )
    issues = validate_criteria_set(ind, cs, _humana_detected().template)
    assert not has_errors(issues)


def test_humana_icd10_codes_present_is_rejected():
    ind = Indication(
        indication_id="ra", indication_name="RA", coverage_status="addressed",
        icd10_codes=["M06.0"],
    )
    issues = validate_indication_codes(ind, _humana_detected().template)
    assert has_errors(issues)


def test_uhc_medical_benefit_proven_tier_accepted():
    ind = Indication(indication_id="ra", indication_name="RA", coverage_status="addressed")
    cs = CriteriaSet(tier="proven", therapy_phase="initial", root=_leaf())
    issues = validate_criteria_set(ind, cs, _uhc_medical_benefit_detected().template)
    assert not has_errors(issues)


def test_uhc_medical_benefit_icd10_present_accepted():
    ind = Indication(
        indication_id="ra", indication_name="RA", coverage_status="addressed",
        icd10_codes=["M06.0"],
    )
    issues = validate_indication_codes(ind, _uhc_medical_benefit_detected().template)
    assert not has_errors(issues)


def test_validate_indication_aggregates_all_criteria_sets():
    ind = Indication(
        indication_id="ra", indication_name="RA", coverage_status="addressed",
        icd10_codes=["M06.0"],
        criteria_sets=[
            CriteriaSet(tier="proven", therapy_phase=None, root=_leaf()),
        ],
    )
    issues = validate_indication(ind, _humana_detected())
    assert has_errors(issues)
    # Both the icd10 hallucination and the invalid tier should be flagged.
    assert len(issues) >= 2
