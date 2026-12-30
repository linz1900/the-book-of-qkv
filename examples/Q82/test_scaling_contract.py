import pytest
import torch
from solution import apply_rope_with_scaling as apply


@pytest.mark.parametrize("mode,angles", [
    ("none", [6., .06]), ("linear", [3., .03]), ("ntk", [6., .03])])
def test_angles(mode, angles):
    x = torch.tensor([[[[1., 1., 0., 0.]]]])
    out, _ = apply(x, x, torch.tensor([[6]]), mode, 8, 4, 4)
    a = torch.tensor(angles)
    torch.testing.assert_close(out.flatten(), torch.cat((a.cos(), a.sin())))


def test_bad_lengths():
    x = torch.ones(1, 1, 1, 2)
    for mode, n in [("ntk", 8), ("linear", 0), ("unknown", 8)]:
        with pytest.raises(ValueError):
            apply(x, x, torch.tensor([[0]]), mode, n, 4, 2)


def test_dynamic_batch_independence():
    x = torch.randn(2, 1, 1, 4)
    p = torch.tensor([[1], [8]])
    both, _ = apply(x, x, p, "dynamic", 16, 4, 4)
    alone, _ = apply(x[:1], x[:1], p[:1], "dynamic", 16, 4, 4)
    torch.testing.assert_close(alone, both[:1])


def test_yarn_band_edges_and_gain():
    import math
    # at d=64, L=2048 the first band stays fast and the last stretches by 4
    x = torch.zeros(1,1,1,64, dtype=torch.float64)
    x[..., :32] = 1.
    pos = torch.tensor([[5]])
    a,_ = apply(x, x, pos, "yarn", 8192, 2048, 64)
    gain = 1 + .1 * math.log(4)
    assert a[...,0].item() == pytest.approx(gain * math.cos(5))
    assert a[...,63].item() == pytest.approx(gain * math.sin(5 / 4 / 10000**(62/64)))
    with pytest.raises(ValueError):
        apply(x, x, pos, "yarn", 1024, 2048, 64)


def test_same_suffix_and_short_identity():
    from solution import compare_contexts
    import math
    rows = compare_contexts(steps=3, repeats=2)
    assert len(rows) == 10 and {r["length"] for r in rows} == {8,16}
    for r in rows:
        assert r["tokens"] == 8 and r["ppl"] == pytest.approx(math.exp(r["nll"]/8))
        assert r["median_ms"] > 0
        if r["length"] == 8:
            assert r["delta_vs_none"] == pytest.approx(0, abs=1e-6)
    assert any(abs(r["delta_vs_none"]) > 1e-6 for r in rows[5:])
