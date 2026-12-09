from pipeline.chunker import chunk_by_headings, kept_chunks
from pipeline.ingest import Document, Page


def _make_document(full_text: str, page_breaks: list[int]) -> Document:
    """Build a Document with pages split at the given char offsets."""
    bounds = [0] + page_breaks + [len(full_text)]
    pages = []
    offsets = []
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        page_number = i + 1
        pages.append(Page(page_number=page_number, text=full_text[start:end], sha256="x"))
        offsets.append((start, end, page_number))
    return Document(path="fake.pdf", sha256="x", pages=tuple(pages), full_text=full_text, offsets=tuple(offsets))


SECTION_MAP = {
    "keep": {
        "coverage_criteria": ["Coverage Criteria"],
        "codes": ["Applicable Codes"],
    },
    "skip": ["References", "Background"],
}


def test_chunk_by_headings_splits_at_each_heading():
    text = (
        "Background\nSome boilerplate history text.\n"
        "Coverage Criteria\nPatient must be 18 or older.\n"
        "Applicable Codes\nJ1234\n"
        "References\nSome citation."
    )
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)

    labels = [c.label for c in chunks]
    assert labels == ["skip:Background", "coverage_criteria", "codes", "skip:References"]


def test_chunk_by_headings_preamble_kept_not_dropped():
    text = "Policy Number: 12345\nEffective Date: 1/1/2026\nCoverage Criteria\nPatient must be 18."
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)

    assert chunks[0].label == "preamble"
    assert "Policy Number" in chunks[0].text


def test_chunk_by_headings_unclassified_when_no_known_heading_matches():
    text = "This document has no headings the profile recognizes at all."
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)

    assert len(chunks) == 1
    assert chunks[0].label == "unclassified"
    assert chunks[0].text == text


def test_kept_chunks_excludes_skip_and_empty_preamble():
    text = "Background\nhistory\nCoverage Criteria\ncriteria text\nReferences\ncitation"
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)
    kept = kept_chunks(chunks)

    assert all(not c.label.startswith("skip:") for c in kept)
    assert any(c.label == "coverage_criteria" for c in kept)


def test_chunk_by_headings_ignores_table_of_contents_entries():
    # A real UHC PDF puts a dot-leader TOC entry right before the real
    # heading. The TOC line must not be mistaken for a section boundary.
    text = (
        "Table of Contents\n"
        "Coverage Rationale ............................................ 1\n"
        "Applicable Codes .............................................. 6\n"
        "Coverage Criteria\n"
        "Patient must be 18 or older.\n"
        "Applicable Codes\n"
        "J1234\n"
    )
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)

    labels = [c.label for c in chunks]
    assert labels == ["preamble", "coverage_criteria", "codes"]
    coverage_chunk = next(c for c in chunks if c.label == "coverage_criteria")
    assert "Patient must be 18" in coverage_chunk.text
    assert "Table of Contents" not in coverage_chunk.text


def test_chunk_by_headings_tolerates_ocr_typo_in_heading():
    # Real UHC Ebglyss PDF has "2. Coverage Criteriaa:" (typo) instead of
    # the clean heading text in the profile -- must still match.
    text = "Coverage Criteriaa:\nPatient must be 18 or older.\nApplicable Codes\nJ1234\n"
    document = _make_document(text, page_breaks=[])
    chunks = chunk_by_headings(document, SECTION_MAP)

    labels = [c.label for c in chunks]
    assert labels == ["coverage_criteria", "codes"]


def test_chunk_pages_attribute_reflects_page_offsets():
    text = "Coverage Criteria\n" + ("x" * 50) + "\nApplicable Codes\n" + ("y" * 50)
    # Put a page break in the middle of the coverage_criteria chunk.
    page_break = 25
    document = _make_document(text, page_breaks=[page_break])
    chunks = chunk_by_headings(document, SECTION_MAP)

    coverage_chunk = next(c for c in chunks if c.label == "coverage_criteria")
    assert coverage_chunk.pages == (1, 2)
