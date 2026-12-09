import pytest

from pipeline import token_guard


def test_count_tokens_nonzero_for_text():
    assert token_guard.count_tokens("hello world") > 0


def test_fits_budget_true_for_short_text():
    assert token_guard.fits_budget("short text", max_tokens=1000) is True


def test_fits_budget_false_for_tiny_budget():
    text = "word " * 500
    assert token_guard.fits_budget(text, max_tokens=5) is False


def test_split_to_budget_returns_single_chunk_when_under_budget():
    text = "This fits easily."
    chunks = token_guard.split_to_budget(text, max_tokens=1000)
    assert chunks == [text]


def test_split_to_budget_splits_oversized_text_and_preserves_content():
    paragraphs = [f"Paragraph {i} with some filler words to add length. " * 10 for i in range(20)]
    text = "\n\n".join(paragraphs)

    budget = 200
    chunks = token_guard.split_to_budget(text, max_tokens=budget)

    assert len(chunks) > 1
    for chunk in chunks:
        assert token_guard.count_tokens(chunk) <= budget

    # No paragraph's distinctive marker text should be lost.
    rejoined = "".join(chunks)
    for i in range(20):
        assert f"Paragraph {i} " in rejoined


def test_split_to_budget_applies_overlap():
    paragraphs = [f"Paragraph {i} with filler text to make it longer. " * 8 for i in range(10)]
    text = "\n\n".join(paragraphs)

    no_overlap_chunks = token_guard.split_to_budget(text, max_tokens=150, overlap_tokens=0)
    with_overlap_chunks = token_guard.split_to_budget(text, max_tokens=150, overlap_tokens=20)

    assert len(with_overlap_chunks) > 1
    # Overlap chunks repeat trailing context, so they should be longer on
    # average than the no-overlap chunks for the same input and budget.
    avg_len_no_overlap = sum(len(c) for c in no_overlap_chunks) / len(no_overlap_chunks)
    avg_len_with_overlap = sum(len(c) for c in with_overlap_chunks) / len(with_overlap_chunks)
    assert avg_len_with_overlap >= avg_len_no_overlap


def test_split_to_budget_raises_when_atomic_text_too_large():
    huge_single_sentence = "word" * 5000  # no spaces/periods/newlines to split on
    with pytest.raises(token_guard.ChunkTooLargeError):
        token_guard.split_to_budget(huge_single_sentence, max_tokens=10)
