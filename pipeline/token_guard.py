"""Token counting and size guarding.

Fixes "nothing flags a cut": every chunk is measured before it is sent to
the model, and anything over budget is split at a safe boundary (never mid-
sentence) with a small overlap, instead of being silently truncated at a
fixed character count.
"""
from __future__ import annotations

import tiktoken

_ENCODING = tiktoken.get_encoding("o200k_base")

# Paragraph break first, then sentence boundary. Order matters: prefer the
# split that keeps the most structure intact.
_BOUNDARY_SEPARATORS = ["\n\n", "\n", ". "]


class ChunkTooLargeError(Exception):
    """A single unsplittable unit (e.g. one sentence) still exceeds the budget."""


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def fits_budget(text: str, max_tokens: int) -> bool:
    return count_tokens(text) <= max_tokens


def _split_once(text: str) -> list[str] | None:
    for sep in _BOUNDARY_SEPARATORS:
        if sep in text:
            parts = text.split(sep)
            # Re-attach the separator so no text is lost.
            return [p + sep for p in parts[:-1]] + [parts[-1]]
    return None


def split_to_budget(text: str, max_tokens: int, overlap_tokens: int = 0) -> list[str]:
    """Split text into chunks that each fit max_tokens, splitting at the
    largest available boundary (paragraph > line > sentence), with overlap_tokens
    of trailing context repeated at the start of the next chunk.

    Raises ChunkTooLargeError if some atomic piece of text (no boundary left
    to split on) still exceeds max_tokens -- the caller must not swallow this
    into a silent truncation.
    """
    if fits_budget(text, max_tokens):
        return [text]

    pieces = _split_once(text)
    if pieces is None:
        raise ChunkTooLargeError(
            f"Text has no paragraph/line/sentence boundary left to split on "
            f"and still exceeds {max_tokens} tokens ({count_tokens(text)} tokens)."
        )

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = current + piece
        if fits_budget(candidate, max_tokens):
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap = _tail_overlap(current, overlap_tokens)
            current = overlap + piece
        else:
            # A single piece alone exceeds the budget: recurse to split it further.
            chunks.extend(split_to_budget(piece, max_tokens, overlap_tokens))
            current = ""

    if current:
        chunks.append(current)

    return chunks


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    tokens = _ENCODING.encode(text)
    tail = tokens[-overlap_tokens:]
    return _ENCODING.decode(tail)
