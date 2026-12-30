from unittest.mock import patch

import pytest
from solution import RoPEBenchmark


def test_controlled_elapsed_time_and_bad_key():
    bench = RoPEBenchmark(4)
    with patch("solution.time.perf_counter", side_effect=[0., .020]):
        stats = bench.benchmark_implementation("complex", 2, 1024, 5)
    assert stats["throughput"] == pytest.approx(512000)
    assert stats["avg_latency"] == pytest.approx(.004)
    assert stats["peak_extra_bytes"] is None
    with patch("solution.time.perf_counter", return_value=1.):
        with pytest.raises(RuntimeError):
            bench.benchmark_implementation("matrix", 1, 2, 1)

    def wrong_key(*args):
        q, k = bench.rope_standard(*args)
        return q, -k

    bench.rope_complex = wrong_key
    with patch("solution.time.perf_counter") as clock:
        with pytest.raises(AssertionError):
            bench.benchmark_implementation("complex", 1, 2, 1)
        clock.assert_not_called()


def test_reject_invalid_setup_before_timing():
    for width, base in [(-2, 10000.), (4, 1e-50)]:
        with pytest.raises(ValueError):
            RoPEBenchmark(width, base).benchmark_implementation("standard", 1, 1, 1)
