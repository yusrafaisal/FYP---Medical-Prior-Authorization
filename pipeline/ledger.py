"""Coverage ledger: every span of kept text ends up mapped to a leaf or
explicitly ignored. Whatever's left over is flagged for review instead of
silently disappearing -- this is the "no completeness check" gap from
CLAUDE.md problem #7.

Operates on a single document's full_text character-offset space. Register
the "kept" regions (from chunker.kept_chunks) once; as extraction proceeds,
claim spans for leaves that were extracted, or explicitly ignore spans that
were reviewed and judged not-a-criterion. Whatever remains unclaimed and
unignored inside a kept region is a gap.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _subtract(base: list[tuple[int, int]], remove: list[tuple[int, int]]) -> list[tuple[int, int]]:
    remove = _merge_intervals(remove)
    result: list[tuple[int, int]] = []
    for b_start, b_end in _merge_intervals(base):
        cursor = b_start
        for r_start, r_end in remove:
            if r_end <= cursor or r_start >= b_end:
                continue
            if r_start > cursor:
                result.append((cursor, min(r_start, b_end)))
            cursor = max(cursor, r_end)
            if cursor >= b_end:
                break
        if cursor < b_end:
            result.append((cursor, b_end))
    return [iv for iv in result if iv[1] > iv[0]]


@dataclass
class Claim:
    start: int
    end: int
    leaf_id: str


@dataclass
class Ignore:
    start: int
    end: int
    reason: str


class CoverageLedger:
    def __init__(self, kept_regions: list[tuple[int, int]]):
        self._kept = _merge_intervals(kept_regions)
        self._claims: list[Claim] = []
        self._ignores: list[Ignore] = []

    def claim(self, start: int, end: int, leaf_id: str) -> None:
        self._claims.append(Claim(start, end, leaf_id))

    def ignore(self, start: int, end: int, reason: str) -> None:
        self._ignores.append(Ignore(start, end, reason))

    def unaccounted(self) -> list[tuple[int, int]]:
        accounted = [(c.start, c.end) for c in self._claims] + [(i.start, i.end) for i in self._ignores]
        return _subtract(self._kept, accounted)

    def is_fully_accounted(self) -> bool:
        return len(self.unaccounted()) == 0

    def report(self, full_text: str, min_gap_chars: int = 1) -> list[dict]:
        """Return a human-reviewable list of unaccounted spans with their text,
        dropping gaps shorter than min_gap_chars (e.g. stray whitespace)."""
        gaps = []
        for start, end in self.unaccounted():
            if end - start < min_gap_chars:
                continue
            gaps.append({"start": start, "end": end, "text": full_text[start:end]})
        return gaps
