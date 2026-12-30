"""Public test cases for RoPE Benchmark"""

import torch
import pytest
from solution import RoPEBenchmark


class TestBenchmark:
    def test_standard_implementation(self):
        """Test standard RoPE implementation"""
        benchmark = RoPEBenchmark(head_dim=64)

        results = benchmark.benchmark_implementation(
            method="standard",
            batch_size=2,
            seq_len=32,
            num_iterations=10,
        )

        assert "elapsed_time" in results
        assert results["elapsed_time"] > 0

    def test_complex_implementation(self):
        """Test complex RoPE implementation"""
        benchmark = RoPEBenchmark(head_dim=64)

        results = benchmark.benchmark_implementation(
            method="complex",
            batch_size=2,
            seq_len=32,
            num_iterations=10,
        )

        assert results["throughput"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
