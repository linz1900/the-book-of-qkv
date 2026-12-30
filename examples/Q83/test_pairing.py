import pytest
import torch
from solution import RoPEBenchmark


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16])
def test_same_inputs(dtype):
    b = RoPEBenchmark(4)
    x = torch.tensor([[[[1, 0, 0, 0], [2, 1, 3, 2]]]], dtype=dtype)
    k = x.flip(-1)
    pos = torch.tensor([[1, 4]])
    expected = b.rope_standard(x, k, pos)
    assert abs(float(expected[0][0, 0, 0, 2]) - 0.841471) < .001
    for fn in [b.rope_complex, b.rope_matrix]:
        for got, want in zip(fn(x, k, pos), expected, strict=True):
            torch.testing.assert_close(got, want)


def test_no_empty_timing_path():
    b = RoPEBenchmark(8)
    with pytest.raises(ValueError):
        b.benchmark_implementation("missing", 1, 2, 1)
    assert b.benchmark_implementation("matrix", 1, 2, 1)["throughput"] > 0


def test_readable_profile(tmp_path):
    import json
    from solution import RoPEBenchmark
    path = tmp_path / "trace.json"
    table = RoPEBenchmark(8).profile_trace("matrix", path, length=4, iterations=2)
    names = [event.get("name") for event in json.loads(path.read_text())["traceEvents"]]
    assert names.count("rope/matrix") == 2
    assert "CPU" in table
