from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

if __name__ == "__main__":
    result = two_ranks()
    expected = torch.tensor([-2.0, 6.0])
    assert torch.equal(result[0], expected)
    assert torch.equal(result[1], expected)
    assert torch.equal(result / 2, torch.tensor([[-1.0, 3.0], [-1.0, 3.0]]))
    print("per-rank sum", result)
