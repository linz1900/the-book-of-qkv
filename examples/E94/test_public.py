"""
Public test cases for E94: Multi-Resolution Vision Encoder
"""

import pytest
import torch
from solution import (
    MultiResolutionVisionEncoder,
    create_multi_resolution_encoder,
    multi_resolution_encode
)


class TestMultiResolutionEncoder:
    """Public test cases for multi-resolution vision encoding."""

    def test_single_resolution(self):
        """Test with single resolution (should work as baseline)."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            patch_size=16,
            target_num_tokens=64,
            fusion_mode="average"
        )

        images = torch.randn(2, 3, 224, 224)
        features = encoder(images, resolutions=[224])

        assert features.shape == (2, 64, 256)

    def test_dual_resolution(self):
        """Test with two resolutions."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            patch_size=16,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        images = torch.randn(2, 3, 448, 448)
        features = encoder(images, resolutions=[224, 336])

        assert features.shape == (2, 64, 256)

    def test_attention_fusion(self):
        """Test attention-based fusion."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        images = torch.randn(1, 3, 224, 224)
        features = encoder(images, resolutions=[224, 336])

        assert features.shape == (1, 64, 256)
        assert not torch.isnan(features).any()

    def test_concat_fusion(self):
        """Test concatenation fusion."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="concat"
        )

        images = torch.randn(2, 3, 224, 224)
        features = encoder(images, resolutions=[224, 336])

        assert features.shape == (2, 64, 256)

    def test_average_fusion(self):
        """Test average fusion."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        images = torch.randn(2, 3, 224, 224)
        features = encoder(images, resolutions=[224, 336, 448])

        assert features.shape == (2, 64, 256)

    def test_hierarchical_fusion(self):
        """Test hierarchical fusion."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="hierarchical"
        )

        images = torch.randn(2, 3, 224, 224)
        features = encoder(images, resolutions=[224, 336])

        assert features.shape == (2, 64, 256)

    def test_multiple_resolutions(self):
        """Test with multiple resolutions."""
        encoder = create_multi_resolution_encoder(
            feature_dim=512,
            target_num_tokens=100,
            fusion_mode="attention"
        )

        images = torch.randn(1, 3, 512, 512)
        features = encoder(images, resolutions=[224, 336, 448, 512])

        assert features.shape == (1, 100, 512)

    def test_batch_consistency(self):
        """Test that batch size is preserved."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        batch_sizes = [1, 4, 8]
        for bs in batch_sizes:
            images = torch.randn(bs, 3, 224, 224)
            features = encoder(images, resolutions=[224, 336])
            assert features.shape[0] == bs

    def test_different_target_tokens(self):
        """Test with different target token counts."""
        for target_tokens in [64, 128, 256]:
            encoder = create_multi_resolution_encoder(
                feature_dim=256,
                target_num_tokens=target_tokens,
                fusion_mode="average"
            )

            images = torch.randn(2, 3, 224, 224)
            features = encoder(images, resolutions=[224, 336])

            assert features.shape == (2, target_tokens, 256)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
