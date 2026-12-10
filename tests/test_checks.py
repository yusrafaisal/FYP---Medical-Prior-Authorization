"""Offline tests for pipeline/checks.py and scripts/review_record.py (no model calls)."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import checks, ingest

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"
PDF = ROOT / "drug-payer_policies" / "Blue-Shield" / "orencia_blueshield.pdf"
sys.path.insert(0, str(ROOT / "scripts"))


def fake_doc(*pages):
    return SimpleNamespace(full_text="\n".join(pages),
                           pages=[SimpleNamespace(page_number=i + 1, text=t) for i, t in enumerate(pages)])


def ind(criteria, iid="x"):
    return {"indication_id": iid, "indication_name": iid, "criteria_sets": [{
        "therapy_phase": "initial", "root": {"node_type": "group", "operator": "ALL", "children": [
            {"node_type": "criterion", "criterion_id": f"c{i}", "criterion_type": "t", "description": d,
             "parameters": p, "source": {"page": pg}} for i, (d, p, pg) in enumerate(criteria)]}}]}


def test_norm_ignores_punctuation_hyphens_and_nbsp():
    assert checks.norm("Anti‑TNFs, (e.g.)  IL-6") == "anti tnfs e g il 6"


def test_page_missing_and_wrong_page():
    pt = checks.PolicyText(fake_doc("intro text only here", "Patient must be treated with methotrexate first"))
    f = checks.check_pages(ind([("Patient must be treated with methotrexate first", {}, None),
                                ("Patient must be treated with methotrexate first", {}, 1)]), pt)
    assert [x.kind for x in f] == ["page_missing", "page_mismatch"] and "page = 2" in f[0].suggestion


def test_verbatim_passes_and_closed_list_swap_is_an_error():
    pt = checks.PolicyText(fake_doc("Inadequate response to one prior drug (i.e., steroids, immunosuppressants) is required"))
    ok = checks.check_verbatim(ind([("Inadequate response to one prior drug (i.e., steroids, immunosuppressants) is required", {}, 1)]), pt)
    bad = checks.check_verbatim(ind([("Inadequate response to one prior drug (e.g., steroids, immunosuppressants) is required", {}, 1)]), pt)
    assert ok == [] and [x.kind for x in bad] == ["closed_list_changed"] and bad[0].severity == "error"


def test_invented_boundaries_are_flagged_but_real_numbers_are_not():
    pt = checks.PolicyText(fake_doc("< 60 kg 500 mg 2 vials. 60 to 100 kg 750 mg. > 100 kg 1000 mg. Approve for two doses"))
    bands = {"bands": [{"weight_kg_lt": 60, "dose_mg": 500}, {"weight_kg_gte": 60, "weight_kg_lte": 100},
                       {"weight_kg_min": 100.01, "weight_kg_max": 9999}], "min_agents_required": 2}
    f = checks.check_numbers(ind([("d", bands, 1)]), pt)
    flagged = {x.message.split(" =")[0] for x in f if x.kind == "invented_boundary"}
    assert flagged == {"bands[2].weight_kg_min", "bands[2].weight_kg_max"}
    assert not any(x.kind == "number_not_in_pdf" for x in f)   # 60, 100, 500, 750 and the word "two" are all in the PDF


def test_source_items_split_markers_and_skip_lead_ins_and_durations():
    text = ("Meets ONE of the following:\n1. Prescribed by a rheumatologist\n2. Inadequate response to\nmethotrexate or leflunomide\n"
            "Authorization will be issued for 12 months\n•\nPatient is not using any biologic drug\n")
    items = checks.source_items(text)
    assert items == ["Prescribed by a rheumatologist", "Inadequate response to methotrexate or leflunomide",
                     "Patient is not using any biologic drug"][:len(items)] and len(items) == 3


def test_completeness_flags_an_item_no_criterion_covers():
    sl = "1. Prescribed by a rheumatologist\n2. Patient has never received any live vaccine within three months\n"
    f = checks.check_completeness(ind([("Prescribed by a rheumatologist", {}, 1)]), sl)
    assert len(f) == 1 and f[0].kind == "possibly_missing" and "live vaccine" in f[0].evidence


def test_indication_slice_uses_last_heading_and_stops_at_back_matter():
    doc = fake_doc("Conditions\nRA\nJIA\nCoverage Criteria\nRA (rheumatoid)\n1. criterion for RA here today\nJIA\n1. criterion for JIA\nReferences\nstuff")
    pt = checks.PolicyText(doc)
    sl = checks.indication_slice("RA", ["RA", "JIA"], pt)
    assert "criterion for RA" in sl and "criterion for JIA" not in sl and "References" not in sl


# ---- real record + real PDF (skipped when the PDF is not in the checkout) --------------------------------
def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def doc():
    if not PDF.exists():
        pytest.skip("policy PDF not in this checkout")
    d = ingest.extract_pages(str(PDF))
    if d.sha256 != _load("orencia_bsca_corrected.json")["policy_source"]["document_sha256"]:
        pytest.skip("PDF differs from the one the fixtures were built from")
    return d


def test_corrected_orencia_record_has_no_errors_or_warnings(doc):
    f = checks.review(_load("orencia_bsca_corrected.json"), doc)
    assert [x for x in f if x.severity in ("error", "warning")] == []


def test_generated_orencia_draft_shows_its_known_defects(doc):
    kinds = {}
    for x in checks.review(_load("orencia_bsca_draft.json"), doc):
        kinds.setdefault(x.kind, []).append(x)
    assert "closed_list_changed" in kinds                       # i.e. -> e.g.
    assert len(kinds["invented_boundary"]) >= 10                # 59.99, 100.01, 74.999, 9999, 120 ...
    miss = kinds["page_missing"][0]
    assert miss.criterion_id == "psa.mn.init.step_therapy_dmard" and "page = 3" in miss.suggestion
    assert any(x.criterion_id == "gvhd.co.dosing" for x in kinds["no_source_match"])   # the invented renewal-dosing line


def test_review_script_adds_the_lost_one_of_check(doc):
    import review_record
    pt = checks.PolicyText(doc)
    draft = review_record.structure_findings(_load("orencia_bsca_draft.json"), pt)
    fixed = review_record.structure_findings(_load("orencia_bsca_corrected.json"), pt)
    assert any(x.kind == "one_of_flattened" and x.severity == "error" for x in draft)
    assert [x for x in fixed if x.severity == "error"] == []
