"""PDF to page-tagged blocks.

Fixes the "extract_text joins pages with no page markers, so source.page
cannot be trusted" problem: instead of one blob of joined text, this keeps
each page's text plus its exact character range inside the full document
text, so any later code can map a character offset back to a real page
number without the LLM ever having to guess or retype it.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import pymupdf as fitz

# Known boilerplate footer/header lines that PyMuPDF emits as ordinary text
# and that otherwise interleave mid-sentence when pages are joined. Generic
# patterns only -- payer-specific boilerplate belongs in a payer profile,
# not here.
_FOOTER_PATTERNS = [
    re.compile(r"^\s*Page \d+ of \d+\s*$", re.MULTILINE),
    re.compile(r"^\s*©\s*\d{4}.*(All Rights Reserved|Reserved)\.?\s*$", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^\s*Confidential.*$", re.MULTILINE | re.IGNORECASE),
]


def _strip_footers(text: str) -> str:
    for pattern in _FOOTER_PATTERNS:
        text = pattern.sub("", text)
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Page:
    page_number: int  # 1-indexed, matches how a human reads the PDF
    text: str
    sha256: str


@dataclass(frozen=True)
class Document:
    path: str
    sha256: str
    pages: tuple[Page, ...]
    full_text: str
    # offsets[i] = (start, end, page_number) for the i-th page's slice of
    # full_text. end is exclusive.
    offsets: tuple[tuple[int, int, int], ...]

    def page_for_offset(self, char_offset: int) -> int | None:
        """Return the 1-indexed page containing char_offset, or None if out of range."""
        for start, end, page_number in self.offsets:
            if start <= char_offset < end:
                return page_number
        return None


_PAGE_JOINER = "\n\n"


def extract_pages(pdf_path: str) -> Document:
    doc = fitz.open(pdf_path)
    try:
        raw_pages = [doc[i].get_text() for i in range(doc.page_count)]
    finally:
        doc.close()

    pages: list[Page] = []
    offsets: list[tuple[int, int, int]] = []
    full_text_parts: list[str] = []
    cursor = 0

    for i, raw_text in enumerate(raw_pages):
        page_number = i + 1
        cleaned = _strip_footers(raw_text)
        pages.append(Page(page_number=page_number, text=cleaned, sha256=sha256_text(cleaned)))

        full_text_parts.append(cleaned)
        start = cursor
        end = start + len(cleaned)
        offsets.append((start, end, page_number))
        cursor = end + len(_PAGE_JOINER)
        full_text_parts.append(_PAGE_JOINER)

    full_text = "".join(full_text_parts)
    with open(pdf_path, "rb") as f:
        doc_sha256 = hashlib.sha256(f.read()).hexdigest()

    return Document(
        path=pdf_path,
        sha256=doc_sha256,
        pages=tuple(pages),
        full_text=full_text,
        offsets=tuple(offsets),
    )
