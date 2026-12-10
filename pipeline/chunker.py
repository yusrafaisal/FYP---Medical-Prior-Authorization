"""Heading-based chunker, driven by a payer profile's section_map.

Replaces segmentation-by-character-budget (first 40,000 chars) with
segmentation-by-real-heading, using the detected template's own section
names. Nothing is dropped silently: every chunk keeps a label, which is
either a known "keep" section, a known "skip" (boilerplate) section, or
"unclassified" for text under no recognized heading at all -- the caller
decides what to do with "unclassified", but the chunker never discards it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pipeline.ingest import Document


@dataclass(frozen=True)
class Chunk:
    label: str  # a section_map "keep" key, "skip:<name>", "preamble", or "unclassified"
    heading_text: str | None
    text: str
    start: int
    end: int
    pages: tuple[int, ...]


def _build_heading_index(section_map: dict) -> list[tuple[str, str]]:
    """Return [(heading_string, label), ...] for every keep and skip heading,
    longest heading strings first so a longer, more specific heading wins
    over a shorter one that happens to be its prefix."""
    index: list[tuple[str, str]] = []
    for label, aliases in section_map.get("keep", {}).items():
        for alias in aliases:
            index.append((alias, label))
    for alias in section_map.get("skip", []):
        index.append((alias, f"skip:{alias}"))
    index.sort(key=lambda pair: -len(pair[0]))
    return index


def _heading_line_pattern(heading: str) -> re.Pattern:
    """A heading only counts as a real section boundary when it is
    (almost) the entire trimmed line -- e.g. "Coverage Rationale \n". This
    is what rejects a table-of-contents entry like "Coverage Rationale
    .................... 1": the dot-leader and page number are neither
    letters nor a colon, so they don't match the small tolerance below.

    Up to 3 trailing letters and an optional colon are allowed after the
    heading, to survive a real-world PDF typo (e.g. a scanned/OCR'd
    "Coverage Criteriaa:") without also matching a TOC line."""
    core = heading.rstrip(": \t")
    return re.compile(r"(?m)^[ \t]*" + re.escape(core) + r"[a-zA-Z]{0,3}:?[ \t]*$")


def _find_heading_occurrences(full_text: str, heading_index: list[tuple[str, str]]) -> list[tuple[int, str, str]]:
    """Find every occurrence of every known heading as a standalone line,
    returning [(offset, label, heading_text), ...] sorted by offset, with
    overlapping matches at the same start position collapsed to the first
    (longest) heading claimed there."""
    occurrences: list[tuple[int, str, str]] = []
    claimed_starts: set[int] = set()

    for heading, label in heading_index:
        for match in _heading_line_pattern(heading).finditer(full_text):
            idx = match.start()
            if idx not in claimed_starts:
                occurrences.append((idx, label, heading))
                claimed_starts.add(idx)

    occurrences.sort(key=lambda o: o[0])
    return occurrences


def chunk_by_headings(document: Document, section_map: dict) -> list[Chunk]:
    heading_index = _build_heading_index(section_map)
    occurrences = _find_heading_occurrences(document.full_text, heading_index)

    boundaries = [(occ[0], occ[1], occ[2]) for occ in occurrences]
    chunks: list[Chunk] = []

    if not boundaries:
        return [_make_chunk(document, "unclassified", None, 0, len(document.full_text))]

    first_start, _, _ = boundaries[0]
    if first_start > 0:
        chunks.append(_make_chunk(document, "preamble", None, 0, first_start))

    for i, (start, label, heading_text) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(document.full_text)
        chunks.append(_make_chunk(document, label, heading_text, start, end))

    return chunks


def _make_chunk(document: Document, label: str, heading_text: str | None, start: int, end: int) -> Chunk:
    text = document.full_text[start:end]
    pages = tuple(sorted({
        page_number
        for p_start, p_end, page_number in document.offsets
        if p_start < end and p_end > start
    }))
    return Chunk(label=label, heading_text=heading_text, text=text, start=start, end=end, pages=pages)


def build_criteria_span(document: Document, cfg: dict) -> Chunk | None:
    """For layouts where each indication is its own small block (Humana): return ONE chunk that runs from the
    name line of the first indication to the end of the last block, so the name, criteria, exclusions and approval
    duration of every indication stay together.

    cfg (from the payer profile, template key "criteria_span"):
      block_start_marker: line that opens each block's criteria, e.g. "Does the member meet all of the following criteria?"
      block_end_marker:   line that closes each block, e.g. "Back to top"
    The indication's name is the last non-empty line before the first start marker. Returns None if the markers
    are not found, so the caller can report it instead of guessing."""
    text = document.full_text
    start_marker, end_marker = cfg["block_start_marker"], cfg["block_end_marker"]
    first = re.search(r"^[ \t]*" + re.escape(start_marker) + r"[ \t]*$", text, re.M)
    if not first:
        return None
    ends = [m.end() for m in re.finditer(r"^[ \t]*" + re.escape(end_marker) + r"[ \t]*$", text, re.M) if m.end() > first.end()]
    if not ends:
        return None
    before = text[:first.start()].rstrip()
    start = before.rfind("\n") + 1  # beginning of the last non-empty line before the marker = the indication name
    return _make_chunk(document, "coverage_criteria", cfg.get("name", "criteria_span"), start, ends[-1])


def kept_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Chunks the engine should actually feed to extraction: not boilerplate
    skip sections, and not an empty preamble."""
    return [
        c for c in chunks
        if not c.label.startswith("skip:") and not (c.label == "preamble" and not c.text.strip())
    ]
