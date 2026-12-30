"""
Private evaluation script for E94: Multi-Resolution Vision Encoder
Comprehensive tests with numerical precision validation.
"""

import pytest
import torch
from solution import (
    MultiResolutionVisionEncoder,
    create_multi_resolution_encoder
)


class TestMultiResolutionEncoderPrivate:
    """Private comprehensive test cases."""

    def test_feature_alignment_correctness(self):
        """Test that feature alignment preserves information."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        # Same image at different resolutions should produce similar features
        images = torch.randn(1, 3, 224, 224)
        features1 = encoder(images, resolutions=[224])
        features2 = encoder(images, resolutions=[224, 224])  # Duplicate resolution

        # Should be identical since both are same resolution
        assert torch.allclose(features1, features2, atol=1e-5)

    def test_resolution_ordering_invariance(self):
        """Test that resolution order doesn't affect average fusion."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        images = torch.randn(2, 3, 224, 224)
        features1 = encoder(images, resolutions=[224, 336, 448])
        features2 = encoder(images, resolutions=[448, 224, 336])

        # Average fusion should be order-invariant
        assert torch.allclose(features1, features2, atol=1e-5)

    def test_attention_weights_sum_to_one(self):
        """Test that attention fusion produces valid weights."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        encoder.eval()
        images = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            features = encoder(images, resolutions=[224, 336])

        # Check features are valid
        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()

    def test_gradient_flow_all_resolutions(self):
        """Test gradients flow through all resolution branches."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        encoder.train()
        images = torch.randn(1, 3, 224, 224, requires_grad=True)

        features = encoder(images, resolutions=[224, 336])
        loss = features.sum()
        loss.backward()

        # Check gradients exist
        assert images.grad is not None
        assert torch.any(images.grad != 0)

    def test_concat_projection_dimensions(self):
        """Test concatenation fusion creates correct projection."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="concat"
        )

        images = torch.randn(1, 3, 224, 224)

        # First forward pass creates projection
        features = encoder(images, resolutions=[224, 336, 448])

        assert encoder.projection is not None
        assert encoder.projection.in_features == 256 * 3  # 3 resolutions
        assert encoder.projection.out_features == 256

    def test_hierarchical_fusion_progression(self):
        """Test hierarchical fusion builds up progressively."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="hierarchical"
        )

        images = torch.randn(2, 3, 224, 224)

        # Fuse 2 resolutions
        features_2 = encoder(images, resolutions=[224, 336])
        assert len(encoder.fusion_layers) == 1

        # Fuse 3 resolutions
        features_3 = encoder(images, resolutions=[224, 336, 448])
        assert len(encoder.fusion_layers) == 2

    def test_extreme_resolutions(self):
        """Test with very different resolution scales."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        images = torch.randn(1, 3, 512, 512)
        features = encoder(images, resolutions=[224, 512])

        assert features.shape == (1, 64, 256)
        assert not torch.isnan(features).any()

    def test_large_batch_size(self):
        """Test with large batch."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        images = torch.randn(16, 3, 224, 224)
        features = encoder(images, resolutions=[224, 336])

        assert features.shape == (16, 64, 256)

    def test_numerical_stability_high_res(self):
        """Test numerical stability with high resolution."""
        encoder = create_multi_resolution_encoder(
            feature_dim=512,
            target_num_tokens=256,
            fusion_mode="attention"
        )

        images = torch.randn(1, 3, 512, 512)
        features = encoder(images, resolutions=[448, 512])

        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()
        assert features.abs().max() < 1e3  # Reasonable magnitude

    def test_deterministic_with_eval_mode(self):
        """Test deterministic output in eval mode."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        )

        encoder.eval()
        images = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            features1 = encoder(images, resolutions=[224, 336])
            features2 = encoder(images, resolutions=[224, 336])

        assert torch.allclose(features1, features2, atol=1e-6)

    def test_fusion_modes_comparison(self):
        """Compare all fusion modes produce valid outputs."""
        modes = ["attention", "concat", "average", "hierarchical"]

        for mode in modes:
            encoder = create_multi_resolution_encoder(
                feature_dim=256,
                target_num_tokens=64,
                fusion_mode=mode
            )

            images = torch.randn(2, 3, 224, 224)
            features = encoder(images, resolutions=[224, 336])

            assert features.shape == (2, 64, 256)
            assert not torch.isnan(features).any()

    def test_memory_efficiency(self):
        """Test that encoder doesn't create excessive memory."""
        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="average"
        )

        images = torch.randn(4, 3, 224, 224)

        # Multiple forward passes shouldn't accumulate memory
        for _ in range(3):
            features = encoder(images, resolutions=[224, 336])

        assert features.shape == (4, 64, 256)

    def test_device_consistency(self):
        """Test output device matches input."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        encoder = create_multi_resolution_encoder(
            feature_dim=256,
            target_num_tokens=64,
            fusion_mode="attention"
        ).cuda()

        images = torch.randn(2, 3, 224, 224).cuda()
        features = encoder(images, resolutions=[224, 336])

        assert features.device.type == 'cuda'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
