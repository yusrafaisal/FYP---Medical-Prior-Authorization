import pymupdf as fitz

from pipeline import ingest


def _make_pdf(tmp_path, pages_text):
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    path = tmp_path / "test.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def test_extract_pages_count_and_order(tmp_path):
    pdf_path = _make_pdf(tmp_path, ["Page one content", "Page two content", "Page three content"])
    document = ingest.extract_pages(pdf_path)

    assert len(document.pages) == 3
    assert [p.page_number for p in document.pages] == [1, 2, 3]
    assert "Page one" in document.pages[0].text
    assert "Page two" in document.pages[1].text
    assert "Page three" in document.pages[2].text


def test_page_for_offset_maps_correctly(tmp_path):
    pdf_path = _make_pdf(tmp_path, ["alpha content here", "beta content here"])
    document = ingest.extract_pages(pdf_path)

    first_page_offset = document.full_text.index("alpha")
    second_page_offset = document.full_text.index("beta")

    assert document.page_for_offset(first_page_offset) == 1
    assert document.page_for_offset(second_page_offset) == 2


def test_page_for_offset_out_of_range_returns_none(tmp_path):
    pdf_path = _make_pdf(tmp_path, ["only page"])
    document = ingest.extract_pages(pdf_path)
    assert document.page_for_offset(len(document.full_text) + 1000) is None


def test_document_sha256_is_stable_for_same_file(tmp_path):
    pdf_path = _make_pdf(tmp_path, ["stable content"])
    doc1 = ingest.extract_pages(pdf_path)
    doc2 = ingest.extract_pages(pdf_path)
    assert doc1.sha256 == doc2.sha256


def test_strip_footers_removes_page_number_lines():
    raw = "Some real content\nPage 3 of 12\nMore real content"
    cleaned = ingest._strip_footers(raw)
    assert "Page 3 of 12" not in cleaned
    assert "Some real content" in cleaned
    assert "More real content" in cleaned


def test_strip_footers_removes_copyright_line():
    raw = "Criteria text here\n© 2026 UnitedHealthcare All Rights Reserved.\nNext criterion"
    cleaned = ingest._strip_footers(raw)
    assert "All Rights Reserved" not in cleaned
    assert "Criteria text here" in cleaned
    assert "Next criterion" in cleaned
