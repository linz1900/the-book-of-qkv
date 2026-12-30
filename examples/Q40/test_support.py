from solution import beam_search


def test_fewer_than_requested():
    result = beam_search(lambda _: (0., -float("inf")), width=3, n_best=3)
    assert len(result) == 1 and result[0].tokens == (0,) and result[0].ended
