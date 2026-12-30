import torch
from solution import TemperatureSampler


def test_tiny_positive_temperature_preserves_ties():
    sampler = TemperatureSampler(temperature=1e-60)
    for dtype in [torch.float16, torch.float32, torch.float64]:
        x = torch.tensor([[1., 0., 0.], [1., 1., 0.]], dtype=dtype)
        expected = x.new_tensor([[1., 0., 0.], [.5, .5, 0.]])
        torch.testing.assert_close(sampler.get_probabilities(x), expected)
        assert sampler.sample(x)[0].item() == 0
