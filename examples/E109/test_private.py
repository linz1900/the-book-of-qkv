"""Private evaluation for E109"""
import pytest
import torch
from solution import TemporalVideoEncoder

class TestTemporalVideoPrivate:
    def test_gradient_flow(self):
        encoder = TemporalVideoEncoder(256)
        video = torch.randn(1, 8, 3, 112, 112, requires_grad=True)
        features = encoder(video)
        features.sum().backward()
        assert video.grad is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
