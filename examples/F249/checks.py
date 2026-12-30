from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

if __name__ == "__main__":
    full = one_step()
    both = train_pair()
    assert full[0].item() == -15.0
    assert full[1].item() == 2.5
    torch.testing.assert_close(both, full.expand(2, -1))
    assert torch.all(both[:, 1] != 1.0)
    print("full / DDP [gradient, weight]", full, both)
