from solution import mismatch
def test_actual_none_is_not_a_missing_tail():
    assert mismatch([None],[])==(0,None,None)
    assert mismatch([None],[None]) is None
