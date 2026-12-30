from worked_example import check, receipt


def test_same_deduplicator_in_both_examples():
    assert receipt()[1] == [("text", "red cats"), ("image", b"red cat")]
    check()
