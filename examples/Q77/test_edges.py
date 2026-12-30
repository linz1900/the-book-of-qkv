import torch
from solution import DynamicRoPE


def test_only_requested_intervals_reach_outer_product(monkeypatch):
    rope = DynamicRoPE(4, 128, 1.5)
    seen = []
    outer = torch.outer

    def trace(positions, freq):
        seen.append(positions.clone())
        return outer(positions, freq)

    monkeypatch.setattr(torch, "outer", trace)
    x = torch.ones(1, 1, 1, 4)
    for pos in (127, 128, 128, 100000):
        rope.apply_rope(x, x, torch.tensor([[pos]]))
    assert len(seen) == 2
    for vector, start, end in zip(seen, [128, 192], [192, 100001]):
        torch.testing.assert_close(vector, torch.arange(start, end).float())
    assert rope.get_current_max_length() == 100001
    empty = DynamicRoPE(4, 0, 4.)
    empty.apply_rope(x, x, torch.tensor([[0]]))
    assert empty.get_current_max_length() == 1


def test_reject_phase_overflow_without_touching_prefix():
    import pytest
    r = DynamicRoPE(32, 4, theta=torch.finfo(torch.float32).tiny)
    cos, sin = r.cos_cached.clone(), r.sin_cached.clone()
    with pytest.raises(ValueError, match="phase"):
        r.extend_to_length(4097)
    assert r.get_current_max_length() == 4
    assert torch.equal(r.cos_cached, cos) and torch.equal(r.sin_cached, sin)
