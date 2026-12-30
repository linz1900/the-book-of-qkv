import pytest
import torch
from solution import DecoderBlock


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_prefix_and_two_residuals(activation):
    m = DecoderBlock(2, 1, 4, dropout=0., activation=activation).eval()
    with torch.no_grad():
        m.attn.qkv_proj.weight.zero_()
        m.attn.qkv_proj.weight[-2:].copy_(torch.eye(2))
        m.attn.out_proj.weight.copy_(torch.eye(2))
        m.mlp.fc2.weight.zero_()
    x = torch.tensor([[[1., -1.]] * 3], requires_grad=True)
    y = x.detach().clone()
    y[:, -1] *= -1
    for mask in [None, torch.ones(3, 3), torch.ones(1, 3, 3, dtype=torch.bool)]:
        out = m(x, mask)
        torch.testing.assert_close(out, x + m.ln1(x))
        torch.testing.assert_close(out[:, :2], m(y, mask)[:, :2], atol=0, rtol=0)
        out[:, :2, 0].sum().backward()
        assert x.grad[0, -1].count_nonzero() == 0
    # Counterexample from the old implementation. With zero Q/K the unrestricted
    # average of V changes by two thirds of the normalized first channel.
    diff = (m.ln1(x) - m.ln1(y)).mean(1).abs().max()
    assert diff.item() == pytest.approx(.666663, abs=1e-5)
    assert torch.equal(m(x, torch.zeros(3, 3)), x)
    for invalid in [torch.ones(2, 2), torch.full((3, 3), -torch.inf)]:
        with pytest.raises(ValueError):
            m(x, invalid)


def test_mask_can_restrict_a_past_key():
    torch.manual_seed(2026)
    m = DecoderBlock(8, 2, 12).eval()
    a = torch.randn(2, 3, 8)
    b = a.clone()
    b[:, 0] *= -1
    only_current = torch.eye(3).expand(2, -1, -1)
    torch.testing.assert_close(m(a, only_current)[:, 1:], m(b, only_current)[:, 1:])
    assert not torch.allclose(m(a)[:, 1:], m(b)[:, 1:])
