from solution import LinearWrapper


def test_size_checks_do_not_detect_equal_length_swaps():
    m = LinearWrapper([[1,2],[3,4]],2)
    assert m.forward([[1,2]]).tolist() == [[5,11]]
    m.parts.reverse()
    assert m.forward([[1,2]]).tolist() == [[11,5]]
