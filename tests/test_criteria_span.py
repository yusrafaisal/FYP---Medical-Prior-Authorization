"""Offline tests for the Cigna/Humana crash fix: criteria_labels, criteria_span, non-breaking spaces."""
from pathlib import Path
import pytest
from pipeline import chunker, ingest, orchestrate, payer_profile

POLICIES = Path(__file__).resolve().parent.parent / "drug-payer_policies"
CFG = {"block_start_marker": "Does the member meet all of the following criteria?", "block_end_marker": "Back to top"}


class _Doc:
    """Minimal stand-in for ingest.Document."""
    def __init__(self, text):
        self.full_text = text
        self.offsets = [(0, len(text), 1)]


TEXT = ("Intro\nListed Indications\nRA\nJIA\n"
        "RA\nDoes the member meet all of the following criteria?\nCriteria #1\nA\nApproval Duration\nBack to top\n"
        "JIA\nDoes the member meet all of the following criteria?\nCriteria #1\nB\nApproval Duration\nBack to top\n"
        "Background\nblah\n")


def test_span_runs_from_first_name_to_last_end_marker():
    c = chunker.build_criteria_span(_Doc(TEXT), CFG)
    assert c.text.startswith("RA\nDoes the member") and c.text.rstrip().endswith("Back to top")
    assert "Background" not in c.text and "Listed Indications" not in c.text
    assert c.label == "coverage_criteria" and c.text.count("Back to top") == 2


def test_span_missing_markers_returns_none():
    assert chunker.build_criteria_span(_Doc("nothing here"), CFG) is None
    assert chunker.build_criteria_span(_Doc("x\nDoes the member meet all of the following criteria?\n"), CFG) is None


def test_nbsp_is_normalised_on_ingest():
    pdf = POLICIES / "Humana" / "orencia_humana.pdf"
    if not pdf.exists():
        pytest.skip("policy PDFs not in this checkout")
    doc = ingest.extract_pages(str(pdf))
    assert " " not in doc.full_text and "Pharmacy Coverage Policy" in doc.full_text


@pytest.mark.parametrize("payer,folder", [("cigna", "Cigna"), ("humana", "Humana")])
def test_every_policy_pdf_yields_a_criteria_chunk(payer, folder):
    pdfs = sorted((POLICIES / folder).glob("*.pdf"))
    if not pdfs:
        pytest.skip("policy PDFs not in this checkout")
    for pdf in pdfs:
        doc = ingest.extract_pages(str(pdf))
        det = payer_profile.detect_template(payer_profile.load_profile(payer), doc.full_text)
        if det.template.get("criteria_span"):
            chunks = [chunker.build_criteria_span(doc, det.template["criteria_span"])]
        else:
            kept = chunker.kept_chunks(chunker.chunk_by_headings(doc, det.template["section_map"]))
            chunks = [c for c in kept if c.label in det.template["criteria_labels"]
                      and len(c.text.replace(c.heading_text or "", "", 1).strip()) >= 50]
        assert chunks and all(c is not None and len(c.text) > 100 for c in chunks), pdf.name


def test_error_names_the_sections_found(tmp_path, monkeypatch):
    pdf = POLICIES / "UHC" / "xolair_uhc.pdf"
    if not pdf.exists():
        pytest.skip("policy PDFs not in this checkout")
    prof = payer_profile.load_profile("uhc")
    for t in prof["templates"]:
        t["criteria_labels"] = ["no_such_section"]
    monkeypatch.setattr(payer_profile, "load_profile", lambda _p: prof)
    with pytest.raises(ValueError, match="Sections found"):
        orchestrate.extract_document(str(pdf), "uhc", "m")
