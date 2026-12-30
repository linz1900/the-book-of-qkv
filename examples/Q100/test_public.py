"""Public tests for Q100"""
import pytest
import torch
from solution import PointCloudEncoder

class TestPointCloudEncoder:
    def test_basic_encoding(self):
        encoder = PointCloudEncoder(output_dim=512)
        pc = torch.randn(2, 1024, 3)  # 2 clouds, 1024 points each
        emb = encoder(pc)
        assert emb.shape == (2, 512)

    def test_permutation_invariance(self):
        encoder = PointCloudEncoder(output_dim=256)
        encoder.eval()
        pc = torch.randn(1, 100, 3)

        # Shuffle points
        idx = torch.randperm(100)
        pc_shuffled = pc[:, idx, :]

        with torch.no_grad():
            emb1 = encoder(pc)
            emb2 = encoder(pc_shuffled)

        assert torch.allclose(emb1, emb2, atol=1e-5)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
