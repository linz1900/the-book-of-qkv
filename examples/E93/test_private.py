"""
Private evaluation script for E93: Interleaved Image-Text Sequences
Comprehensive tests with numerical precision validation.
"""

import pytest
import torch
import torch.nn as nn
from solution import (
    process_interleaved_batch,
    InterleavedVisionLanguageProcessor,
    create_interleaved_processor
)


class TestInterleavedSequencesPrivate:
    """Private comprehensive test cases."""

    def test_embedding_continuity(self):
        """Test that embeddings are continuous without gaps."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Set to eval mode for deterministic behavior
        processor.eval()

        input_ids = torch.tensor([[10, 100, 20, 100, 30]])
        images = [[torch.randn(3, 224, 224), torch.randn(3, 224, 224)]]

        with torch.no_grad():
            embeddings, attention_mask = processor(input_ids, images)

        # Check that all attended positions have non-zero embeddings
        attended_positions = attention_mask[0] == 1
        attended_embeddings = embeddings[0, attended_positions]

        # Should not have any zero embeddings in attended positions
        assert torch.any(attended_embeddings != 0, dim=-1).all()

    def test_image_ordering_preservation(self):
        """Test that images are inserted in correct order."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        processor.eval()

        # Create distinct images
        img1 = torch.ones(3, 224, 224) * 1.0
        img2 = torch.ones(3, 224, 224) * 2.0
        img3 = torch.ones(3, 224, 224) * 3.0

        input_ids = torch.tensor([[10, 100, 20, 100, 30, 100, 40]])
        images = [[img1, img2, img3]]

        with torch.no_grad():
            embeddings, _ = processor(input_ids, images)

        # Process images separately to verify ordering
        with torch.no_grad():
            vision1 = processor.vision_encoder(img1.unsqueeze(0))
            proj1 = processor.projector(vision1).squeeze(0)

            vision2 = processor.vision_encoder(img2.unsqueeze(0))
            proj2 = processor.projector(vision2).squeeze(0)

            vision3 = processor.vision_encoder(img3.unsqueeze(0))
            proj3 = processor.projector(vision3).squeeze(0)

        # Extract image regions from output
        # Position 1 (after token 10): should be img1
        # Position 6 (after token 20): should be img2
        # Position 11 (after token 30): should be img3

        # Token at position 0, then 4 vision tokens
        img1_region = embeddings[0, 1:5]
        img2_region = embeddings[0, 6:10]
        img3_region = embeddings[0, 11:15]

        assert torch.allclose(img1_region, proj1, atol=1e-5)
        assert torch.allclose(img2_region, proj2, atol=1e-5)
        assert torch.allclose(img3_region, proj3, atol=1e-5)

    def test_large_batch_different_lengths(self):
        """Test large batch with varying sequence lengths and image counts."""
        processor = create_interleaved_processor(
            vocab_size=200,
            hidden_dim=512,
            vision_dim=256,
            num_vision_tokens=8,
            image_token_id=200
        )

        batch_size = 8
        input_ids_list = [
            torch.tensor([10, 200, 20]),  # 1 image
            torch.tensor([10, 20, 30, 40]),  # 0 images
            torch.tensor([200, 200, 10]),  # 2 images at start
            torch.tensor([10, 200, 20, 200, 30, 200]),  # 3 images
            torch.tensor([10]),  # 0 images, single token
            torch.tensor([200]),  # 1 image only
            torch.tensor([10, 20, 200, 30, 40, 50]),  # 1 image in middle
            torch.tensor([10, 20, 30, 200, 200]),  # 2 images at end
        ]

        # Pad input_ids to same length
        max_len = max(seq.shape[0] for seq in input_ids_list)
        input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
        for i, seq in enumerate(input_ids_list):
            input_ids[i, :len(seq)] = seq

        images = [
            [torch.randn(3, 224, 224)],
            [],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224), torch.randn(3, 224, 224)],
            [],
            [torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224)],
        ]

        embeddings, attention_mask = processor(input_ids, images)

        # Verify shapes
        assert embeddings.shape[0] == batch_size
        assert attention_mask.shape[0] == batch_size

        # Verify each sequence has correct length
        expected_lengths = [
            3 - 1 + 8,  # 10
            4,  # 4
            3 - 2 + 16,  # 17
            6 - 3 + 24,  # 27
            1,  # 1
            1 - 1 + 8,  # 8
            6 - 1 + 8,  # 13
            5 - 2 + 16,  # 19
        ]

        for i, expected_len in enumerate(expected_lengths):
            assert attention_mask[i].sum() == expected_len

    def test_gradient_flow(self):
        """Test that gradients flow through the entire pipeline."""
        processor = create_interleaved_processor(
            vocab_size=50,
            hidden_dim=128,
            vision_dim=64,
            num_vision_tokens=4,
            image_token_id=50
        )

        processor.train()

        input_ids = torch.tensor([[10, 50, 20]])
        images = [[torch.randn(3, 224, 224, requires_grad=True)]]

        embeddings, _ = processor(input_ids, images)

        # Compute dummy loss
        loss = embeddings.sum()
        loss.backward()

        # Check gradients exist
        assert images[0][0].grad is not None
        assert processor.vision_encoder.proj.weight.grad is not None
        assert processor.projector.proj.weight.grad is not None
        assert processor.text_embedding.weight.grad is not None

    def test_deterministic_output(self):
        """Test that same input produces same output."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        processor.eval()

        input_ids = torch.tensor([[10, 100, 20, 100, 30]])
        img1 = torch.randn(3, 224, 224)
        img2 = torch.randn(3, 224, 224)
        images = [[img1, img2]]

        with torch.no_grad():
            embeddings1, mask1 = processor(input_ids, images)
            embeddings2, mask2 = processor(input_ids, images)

        assert torch.allclose(embeddings1, embeddings2, atol=1e-6)
        assert torch.equal(mask1, mask2)

    def test_extreme_image_counts(self):
        """Test handling of extreme numbers of images."""
        processor = create_interleaved_processor(
            vocab_size=500,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=500
        )

        # Many images
        num_images = 10
        input_ids = torch.tensor([[500] * num_images + [10, 20]])
        images = [[torch.randn(3, 224, 224) for _ in range(num_images)]]

        embeddings, attention_mask = processor(input_ids, images)

        expected_len = (num_images + 2) - num_images + num_images * 4
        assert attention_mask.sum() == expected_len

    def test_mixed_batch_edge_cases(self):
        """Test batch with various edge cases combined."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Mix of edge cases
        input_ids = torch.tensor([
            [100, 0, 0, 0],  # Image at start, rest padding
            [10, 20, 100, 0],  # Image at end
            [10, 20, 30, 40],  # No images
            [100, 100, 100, 0],  # All images
        ])

        images = [
            [torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224)],
            [],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224), torch.randn(3, 224, 224)],
        ]

        embeddings, attention_mask = processor(input_ids, images)

        # Verify all sequences processed
        assert embeddings.shape[0] == 4
        assert attention_mask.shape[0] == 4

        # Verify positive attention for all sequences
        assert all(attention_mask[i].sum() > 0 for i in range(4))

    def test_numerical_precision(self):
        """Test numerical precision of embeddings."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        processor.eval()

        # Use specific values
        processor.text_embedding.weight.data.fill_(1.0)
        processor.projector.proj.weight.data.fill_(0.5)
        processor.projector.proj.bias.data.fill_(0.1)

        input_ids = torch.tensor([[10, 100, 20]])
        images = [[torch.ones(3, 224, 224)]]

        with torch.no_grad():
            embeddings, _ = processor(input_ids, images)

        # Text embeddings should be all 1.0
        text_emb1 = embeddings[0, 0]
        assert torch.allclose(text_emb1, torch.ones_like(text_emb1), atol=1e-5)

    def test_device_consistency(self):
        """Test that output device matches input device."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        ).cuda()

        input_ids = torch.tensor([[10, 100, 20]]).cuda()
        images = [[torch.randn(3, 224, 224).cuda()]]

        embeddings, attention_mask = processor(input_ids, images)

        assert embeddings.device.type == 'cuda'
        assert attention_mask.device.type == 'cuda'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
