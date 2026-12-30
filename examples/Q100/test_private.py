"""Private evaluation for Q100"""
import pytest
import torch
from solution import PointCloudEncoder

class TestPointCloudPrivate:
    def test_variable_point_counts(self):
        """Test different numbers of points."""
        encoder = PointCloudEncoder(512)
        for n_points in [512, 1024, 2048]:
            pc = torch.randn(1, n_points, 3)
            emb = encoder(pc)
            assert emb.shape == (1, 512)

    def test_gradient_flow(self):
        encoder = PointCloudEncoder(256)
        pc = torch.randn(2, 512, 3, requires_grad=True)
        emb = encoder(pc)
        emb.sum().backward()
        assert pc.grad is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
