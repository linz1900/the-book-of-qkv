"""Public tests for Q101"""
import pytest
import torch
from solution import TemporalVideoEncoder

class TestTemporalVideoEncoder:
    def test_basic_encoding(self):
        encoder = TemporalVideoEncoder(output_dim=512)
        video = torch.randn(2, 8, 3, 112, 112)  # 2 videos, 8 frames
        features = encoder(video)
        assert features.shape[0] == 2
        assert features.shape[2] == 512

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
