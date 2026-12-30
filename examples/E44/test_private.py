"""Private evaluation for RoPE Benchmark"""

import torch
import pytest
from solution import RoPEBenchmark


class TestPerformanceComparison:
    def test_both_methods_work(self):
        """Test that both methods produce valid results"""
        benchmark = RoPEBenchmark(head_dim=64)

        standard_results = benchmark.benchmark_implementation(
            "standard", 4, 64, 20
        )
        complex_results = benchmark.benchmark_implementation(
            "complex", 4, 64, 20
        )

        assert standard_results["elapsed_time"] > 0
        assert complex_results["elapsed_time"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
