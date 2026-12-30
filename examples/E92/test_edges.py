import pytest
from solution import pool


def test_masked_none_is_data_but_a_missing_flag_is_an_error():
    assert pool(iter([8, 0, None]), iter([1, 1, 0])) == [4, None]
    for flags in ([1, 1], [1, 1, 0, 0]):
        with pytest.raises(ValueError):
            pool(iter([8, 0, None]), iter(flags))


def test_mean_survives_intermediate_overflow():
    from solution import pool
    assert pool([1e308, 1e308], [1, 1]) == [1e308]
