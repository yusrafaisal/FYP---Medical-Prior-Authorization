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
from collections import Counter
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


# "Effective: 02/01/2026 Page 3 of 7" -- a page number glued to the end of a
# header line. The patterns above only catch a page number alone on its line.
_INLINE_PAGE_NUMBER = re.compile(r"[ \t]*\bPage \d+ of \d+[ \t]*$", re.MULTILINE)


def _strip_footers(text: str) -> str:
    for pattern in _FOOTER_PATTERNS:
        text = pattern.sub("", text)
    return _INLINE_PAGE_NUMBER.sub("", text)


# Running headers/footers ("omalizumab (Xolair)", "Effective: 05/01/2026")
# are repeated on every page. If left in, they land BETWEEN a label and its
# value when a page break falls there ("Coverage Period:" at the bottom of
# one page, "Yearly" on the next), so deterministic parsing and the model both
# lose the value. Detected generically: a line that sits at the top or bottom
# edge of at least half of the pages (min 3) is page furniture. Page 1 is never
# touched, because it carries the real title and header facts.
_EDGE_TOP_LINES = 6
_EDGE_BOTTOM_LINES = 4


def _normalize_repeat_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_line_indexes(lines: list[str]) -> set[int]:
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    return set(non_empty[:_EDGE_TOP_LINES]) | set(non_empty[-_EDGE_BOTTOM_LINES:])


def strip_running_lines(pages: list[str]) -> list[str]:
    n = len(pages)
    if n < 3:
        return list(pages)
    threshold = max(3, (n + 1) // 2)
    split = [page.split("\n") for page in pages]

    counts: Counter = Counter()
    for lines in split[1:]:
        keys = {_normalize_repeat_key(lines[i]) for i in _edge_line_indexes(lines)}
        counts.update(k for k in keys if k)
    repeated = {k for k, c in counts.items() if c >= threshold}
    if not repeated:
        return list(pages)

    cleaned = [pages[0]]
    for lines in split[1:]:
        edges = _edge_line_indexes(lines)
        kept = [line for i, line in enumerate(lines) if not (i in edges and _normalize_repeat_key(line) in repeated)]
        cleaned.append("\n".join(kept))
    return cleaned


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Page:
    page_number: int  # 1-indexed, matches how a human reads the PDF
    text: str
    sha256: str
    raw_text: str = ""  # before header/footer stripping; metadata (e.g. "Effective: 05/01/2026") reads this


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
        # Humana PDFs put non-breaking spaces (\xa0) between words, which breaks every heading/phrase match.
        # Swapping each one for a normal space keeps the text the same length, so page offsets stay valid.
        raw_pages = [doc[i].get_text().replace("\u00a0", " ") for i in range(doc.page_count)]
    finally:
        doc.close()

    pages: list[Page] = []
    offsets: list[tuple[int, int, int]] = []
    full_text_parts: list[str] = []
    cursor = 0

    footer_free = [_strip_footers(t) for t in raw_pages]
    cleaned_pages = strip_running_lines(footer_free)

    for i, raw_text in enumerate(raw_pages):
        page_number = i + 1
        cleaned = cleaned_pages[i]
        pages.append(Page(page_number=page_number, text=cleaned, sha256=sha256_text(cleaned), raw_text=raw_text))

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
