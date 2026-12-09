from pipeline.ledger import CoverageLedger


def test_fully_accounted_when_claims_cover_everything():
    ledger = CoverageLedger(kept_regions=[(0, 100)])
    ledger.claim(0, 50, leaf_id="leaf.a")
    ledger.claim(50, 100, leaf_id="leaf.b")
    assert ledger.is_fully_accounted() is True
    assert ledger.unaccounted() == []


def test_gap_detected_when_middle_span_unclaimed():
    ledger = CoverageLedger(kept_regions=[(0, 100)])
    ledger.claim(0, 30, leaf_id="leaf.a")
    ledger.claim(70, 100, leaf_id="leaf.b")
    assert ledger.is_fully_accounted() is False
    assert ledger.unaccounted() == [(30, 70)]


def test_ignore_counts_as_accounted():
    ledger = CoverageLedger(kept_regions=[(0, 100)])
    ledger.claim(0, 30, leaf_id="leaf.a")
    ledger.ignore(30, 70, reason="boilerplate restated from prior section")
    ledger.claim(70, 100, leaf_id="leaf.b")
    assert ledger.is_fully_accounted() is True


def test_overlapping_claims_do_not_double_count_as_gaps():
    ledger = CoverageLedger(kept_regions=[(0, 100)])
    ledger.claim(0, 60, leaf_id="leaf.a")
    ledger.claim(40, 100, leaf_id="leaf.b")  # overlaps leaf.a
    assert ledger.is_fully_accounted() is True


def test_multiple_kept_regions_tracked_independently():
    ledger = CoverageLedger(kept_regions=[(0, 50), (200, 250)])
    ledger.claim(0, 50, leaf_id="leaf.a")
    # second region left unclaimed
    assert ledger.unaccounted() == [(200, 250)]


def test_report_includes_gap_text_and_respects_min_gap_chars():
    full_text = "A" * 10 + "GAP TEXT HERE" + "B" * 10
    ledger = CoverageLedger(kept_regions=[(0, len(full_text))])
    ledger.claim(0, 10, leaf_id="leaf.a")
    ledger.claim(23, 33, leaf_id="leaf.b")
    # gap is offset 10..23 -> "GAP TEXT HERE"

    report = ledger.report(full_text)
    assert len(report) == 1
    assert report[0]["text"] == "GAP TEXT HERE"

    tiny_gap_ledger = CoverageLedger(kept_regions=[(0, 5)])
    tiny_gap_ledger.claim(0, 2, leaf_id="leaf.a")
    tiny_gap_ledger.claim(3, 5, leaf_id="leaf.b")
    # 1-char gap at offset 2..3, filtered out by min_gap_chars=2
    assert tiny_gap_ledger.report("ABCDE", min_gap_chars=2) == []
