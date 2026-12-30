import random
from solution import fixture, recover


def test_shape_discovery_and_early_exit(tmp_path):
    fixture(tmp_path, 9, b'{"step":9,"weights":[1,2,3,4]}')
    fixture(tmp_path, 10, b'{"step":10,"weights":[1,2,3]}')
    pending = fixture(tmp_path, 11, b"{}", complete=False)
    for width, expected in [(4, 9), (3, 10)]:
        (state, rng, cursor), failures = recover(tmp_path, width)
        assert state["step"] == expected and cursor == 2 * expected
        assert rng.random() == random.Random(expected).random()
        assert failures == [(11, "not committed or unsupported"),
                            (10, "invalid weight values or shape")][:11-expected]
    pending.rename(tmp_path / ".pending-11")
    result, failures = recover(tmp_path, 3)
    assert result[0]["step"] == 10 and failures == []
