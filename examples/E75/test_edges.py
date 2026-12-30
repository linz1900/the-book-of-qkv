from solution import decode


def test_zero_can_be_a_live_token():
    def stream():
        yield [9, 0, 9]
        yield [9]
        raise AssertionError("read beyond completion")

    histories, rows = decode("ABC", stream(), eos=9)
    assert histories == {"A": [9], "B": [0, 9], "C": [9]} and rows == []
    history, active = decode("ABC", [[9, 0, 9]], eos=9)
    assert history["B"] == [0] and active == ["B"]
