from solution import AttentionWithDropout
import torch, pytest

def test_probability_and_head_limits():
    for args in ((4, 0), (4, 2, -1), (4, 2, .1, 1.1)):
        with pytest.raises(ValueError):
            AttentionWithDropout(*args)
    m = AttentionWithDropout(4, 2, 1., 1.)
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(m(x), x)
    assert m.get_attention_weights(x).shape == (2, 2, 3, 3)
