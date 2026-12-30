"""
Public test cases for Q95: Interleaved Image-Text Sequences
"""

import pytest
import torch
import torch.nn as nn
from solution import (
    process_interleaved_batch,
    InterleavedVisionLanguageProcessor,
    create_interleaved_processor
)


class TestInterleavedSequences:
    """Public test cases for interleaved image-text processing."""

    def test_single_image_sequence(self):
        """Test basic sequence with one image."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Sequence: [10, 20, <image>, 30, 40]
        input_ids = torch.tensor([[10, 20, 100, 30, 40]])
        images = [[torch.randn(3, 224, 224)]]

        embeddings, attention_mask = processor(input_ids, images)

        # Original 5 tokens, replace 1 with 4 vision tokens -> 8 total
        expected_len = 5 - 1 + 4
        assert embeddings.shape == (1, expected_len, 256)
        assert attention_mask.shape == (1, expected_len)
        assert attention_mask.sum() == expected_len

    def test_multiple_images_sequence(self):
        """Test sequence with multiple images."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Sequence: [10, <image>, 20, <image>, 30]
        input_ids = torch.tensor([[10, 100, 20, 100, 30]])
        images = [[torch.randn(3, 224, 224), torch.randn(3, 224, 224)]]

        embeddings, attention_mask = processor(input_ids, images)

        # Original 5 tokens, replace 2 with 4*2 vision tokens -> 11 total
        expected_len = 5 - 2 + 8
        assert embeddings.shape == (1, expected_len, 256)
        assert attention_mask.sum() == expected_len

    def test_batch_with_different_image_counts(self):
        """Test batch where sequences have different numbers of images."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Batch: seq1 has 1 image, seq2 has 2 images
        input_ids = torch.tensor([
            [10, 100, 20, 30, 40],  # 1 image
            [10, 100, 20, 100, 30]  # 2 images
        ])
        images = [
            [torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224)]
        ]

        embeddings, attention_mask = processor(input_ids, images)

        # Seq1: 5 - 1 + 4 = 8
        # Seq2: 5 - 2 + 8 = 11
        # Max length: 11
        assert embeddings.shape == (2, 11, 256)
        assert attention_mask[0].sum() == 8
        assert attention_mask[1].sum() == 11

    def test_no_images_sequence(self):
        """Test sequence with no images (pure text)."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Pure text sequence
        input_ids = torch.tensor([[10, 20, 30, 40, 50]])
        images = [[]]  # No images

        embeddings, attention_mask = processor(input_ids, images)

        # Should maintain original length
        assert embeddings.shape == (1, 5, 256)
        assert attention_mask.sum() == 5

    def test_consecutive_images(self):
        """Test consecutive image tokens."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Sequence: [10, <image>, <image>, 20]
        input_ids = torch.tensor([[10, 100, 100, 20]])
        images = [[torch.randn(3, 224, 224), torch.randn(3, 224, 224)]]

        embeddings, attention_mask = processor(input_ids, images)

        # 4 - 2 + 8 = 10
        expected_len = 10
        assert embeddings.shape == (1, expected_len, 256)
        assert attention_mask.sum() == expected_len

    def test_image_at_boundaries(self):
        """Test images at sequence start and end."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # Start with image
        input_ids_start = torch.tensor([[100, 10, 20, 30]])
        images_start = [[torch.randn(3, 224, 224)]]

        embeddings, mask = processor(input_ids_start, images_start)
        assert embeddings.shape == (1, 7, 256)  # 4 - 1 + 4 = 7

        # End with image
        input_ids_end = torch.tensor([[10, 20, 30, 100]])
        images_end = [[torch.randn(3, 224, 224)]]

        embeddings, mask = processor(input_ids_end, images_end)
        assert embeddings.shape == (1, 7, 256)

    def test_attention_mask_padding(self):
        """Test that attention masks correctly handle padding."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        input_ids = torch.tensor([
            [10, 100, 20, 0, 0],  # Right-pad to match the second row
            [10, 100, 20, 100, 30]  # Longer
        ])
        images = [
            [torch.randn(3, 224, 224)],
            [torch.randn(3, 224, 224), torch.randn(3, 224, 224)]
        ]

        embeddings, attention_mask = processor(input_ids, images)

        # Verify padding is masked correctly
        # 2 text + 4 visual tokens, then 3 text + 2*4 visual tokens.
        assert attention_mask.tolist() == [[1] * 6 + [0] * 5, [1] * 11]
        assert embeddings.shape == (2, 11, 256)
        # Verify padded positions are zeros
        padded_positions = attention_mask[0] == 0
        assert torch.all(embeddings[0, padded_positions] == 0)

    def test_image_count_mismatch_error(self):
        """Test error when image count doesn't match token count."""
        processor = create_interleaved_processor(
            vocab_size=100,
            hidden_dim=256,
            vision_dim=128,
            num_vision_tokens=4,
            image_token_id=100
        )

        # 2 <image> tokens but only 1 image provided
        input_ids = torch.tensor([[10, 100, 20, 100, 30]])
        images = [[torch.randn(3, 224, 224)]]  # Only 1 image

        with pytest.raises(ValueError, match="Found 2 <image> tokens but 1 images"):
            processor(input_ids, images)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
