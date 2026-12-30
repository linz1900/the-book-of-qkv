"""
Solution for E93: Interleaved Image-Text Sequences

Reference implementation of Flamingo-style interleaved vision-language processing.
Handles arbitrary image insertions within text sequences with proper batching and masking.
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


def process_interleaved_batch(
    input_ids: torch.LongTensor,
    images: List[List[torch.Tensor]],
    image_token_id: int,
    vision_encoder: nn.Module,
    projector: nn.Module,
    text_embedding: nn.Embedding,
    *, attention_mask: Optional[torch.Tensor] = None,
    pad_token_id: Optional[int] = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process interleaved image-text sequences with arbitrary image positions.

    Args:
        input_ids: (B, N) token IDs with <image> placeholders
        images: List of B lists, each containing variable number of images
        image_token_id: Special token ID for <image>
        vision_encoder: Produces (M, d) features per image
        projector: Maps vision features from d to D dimensions
        text_embedding: Embedding layer for text tokens

    Returns:
        embeddings: (B, max_seq_len, D) combined embeddings
        attention_mask: (B, max_seq_len) binary attention mask
    """
    batch_size, orig_seq_len = input_ids.shape
    device = input_ids.device
    hidden_dim = text_embedding.embedding_dim

    if not batch_size or len(images) != batch_size:
        raise ValueError("expected one list of images per batch row")
    # An explicit mask takes precedence. Use pad_token_id=None when 0 is text.
    if attention_mask is None:
        active = (torch.ones_like(input_ids, dtype=torch.bool)
                  if pad_token_id is None else input_ids != pad_token_id)
        if image_token_id == pad_token_id:
            raise ValueError("image and padding IDs collide: provide an explicit mask")
    else:
        if attention_mask.shape != input_ids.shape or not (
                (attention_mask == 0) | (attention_mask == 1)).all():
            raise ValueError("expected a binary mask with the same shape as input_ids")
        active = attention_mask.to(device=device, dtype=torch.bool)
    rows = [ids[valid] for ids, valid in zip(input_ids, active)]

    # Validate image counts match <image> token counts
    for b in range(batch_size):
        image_count = (rows[b] == image_token_id).sum().item()
        if len(images[b]) != image_count:
            raise ValueError(
                f"Batch {b}: Found {image_count} <image> tokens but {len(images[b])} images"
            )

    # Step 1: Encode all images and project to LLM dimension
    all_vision_features = []
    num_vision_tokens_per_image = None

    for batch_images in images:
        batch_features = []
        for img in batch_images:
            # Vision encoder: (C, H, W) -> (M, d)
            if img.dim() == 3:
                img = img.unsqueeze(0)  # Add batch dim for encoder
            vision_output = vision_encoder(img)  # (1, M, d)

            # Project to LLM dimension: (1, M, d) -> (1, M, D)
            projected = projector(vision_output)  # (1, M, D)

            if num_vision_tokens_per_image is None:
                num_vision_tokens_per_image = projected.shape[1]

            batch_features.append(projected.squeeze(0))  # (M, D)
        all_vision_features.append(batch_features)

    # Step 2: Build sequences with image tokens inserted
    batch_sequences = []
    batch_lengths = []

    for b in range(batch_size):
        # Get text embeddings for this sequence
        ids = rows[b]
        orig_seq_len = ids.numel()
        # Image placeholders can have an ID outside the text vocabulary.
        text_embeds = text_embedding(ids.masked_fill(ids == image_token_id, 0))  # (N, D)

        # Find positions of <image> tokens
        image_positions = (ids == image_token_id).nonzero(as_tuple=True)[0]

        if len(image_positions) == 0:
            # No images in this sequence
            batch_sequences.append(text_embeds)
            batch_lengths.append(orig_seq_len)
            continue

        # Build sequence by replacing <image> tokens with vision features
        sequence_parts = []
        current_pos = 0

        for img_idx, img_pos in enumerate(image_positions):
            img_pos = img_pos.item()

            # Add text tokens before this image
            if img_pos > current_pos:
                sequence_parts.append(text_embeds[current_pos:img_pos])

            # Add vision features (replace the <image> token)
            vision_feats = all_vision_features[b][img_idx]  # (M, D)
            sequence_parts.append(vision_feats)

            current_pos = img_pos + 1

        # Add remaining text tokens after last image
        if current_pos < orig_seq_len:
            sequence_parts.append(text_embeds[current_pos:])

        # Concatenate all parts
        full_sequence = torch.cat(sequence_parts, dim=0)  # (new_len, D)
        batch_sequences.append(full_sequence)
        batch_lengths.append(full_sequence.shape[0])

    # Step 3: Pad sequences to same length
    max_length = max(batch_lengths)

    padded_embeddings = torch.zeros(
        batch_size, max_length, hidden_dim,
        dtype=batch_sequences[0].dtype,
        device=device
    )

    attention_mask = torch.zeros(
        batch_size, max_length,
        dtype=torch.long,
        device=device
    )

    for b in range(batch_size):
        seq_len = batch_lengths[b]
        padded_embeddings[b, :seq_len] = batch_sequences[b]
        attention_mask[b, :seq_len] = 1

    return padded_embeddings, attention_mask


class InterleavedVisionLanguageProcessor(nn.Module):
    """
    Complete processor for interleaved image-text sequences.
    Handles encoding, projection, and sequence construction.
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        projector: nn.Module,
        text_embedding: nn.Embedding,
        image_token_id: int,
        pad_token_id: Optional[int] = 0
    ):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.text_embedding = text_embedding
        self.image_token_id = image_token_id
        self.pad_token_id = pad_token_id

    def forward(
        self,
        input_ids: torch.LongTensor,
        images: List[List[torch.Tensor]],
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process interleaved sequences.

        Args:
            input_ids: (B, N) with <image> tokens
            images: List of B lists of images

        Returns:
            embeddings: (B, max_len, D)
            attention_mask: (B, max_len)
        """
        return process_interleaved_batch(
            input_ids=input_ids,
            images=images,
            image_token_id=self.image_token_id,
            vision_encoder=self.vision_encoder,
            projector=self.projector,
            text_embedding=self.text_embedding,
            attention_mask=attention_mask,
            pad_token_id=self.pad_token_id
        )


class SimpleVisionEncoder(nn.Module):
    """Simple vision encoder for testing."""

    def __init__(self, vision_dim: int = 512, num_tokens: int = 64, compact: bool = True):
        super().__init__()
        self.num_tokens = num_tokens
        # The legacy 224x224 dense layer costs ~18 GiB at the default size.
        # Pool first in the teaching model. Set compact=False for old weights.
        self.pool = nn.AdaptiveAvgPool2d((8,8)) if compact else nn.Identity()
        side = 8 if compact else 224
        self.proj = nn.Linear(3 * side * side, vision_dim * num_tokens)
        self.vision_dim = vision_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W)
        Returns:
            features: (B, num_tokens, vision_dim)
        """
        B = images.shape[0]
        flat = self.pool(images).reshape(B, -1)
        features = self.proj(flat)
        return features.reshape(B, self.num_tokens, self.vision_dim)


class VisionProjector(nn.Module):
    """Project vision features to LLM dimension."""

    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: (B, M, d)
        Returns:
            projected: (B, M, D)
        """
        return self.proj(vision_features)


def create_interleaved_processor(
    vocab_size: int = 32000,
    hidden_dim: int = 2048,
    vision_dim: int = 512,
    num_vision_tokens: int = 64,
    image_token_id: int = 32000,
    *, pad_token_id: Optional[int] = 0, compact: bool = True
) -> InterleavedVisionLanguageProcessor:
    """
    Factory function to create a complete processor.

    Args:
        vocab_size: Text vocabulary size
        hidden_dim: LLM embedding dimension
        vision_dim: Vision encoder output dimension
        num_vision_tokens: Number of tokens per image
        image_token_id: Special token ID for images

    Returns:
        Complete processor module
    """
    vision_encoder = SimpleVisionEncoder(vision_dim, num_vision_tokens, compact)
    projector = VisionProjector(vision_dim, hidden_dim)
    text_embedding = nn.Embedding(vocab_size + 1, hidden_dim)  # +1 for image token

    return InterleavedVisionLanguageProcessor(
        vision_encoder=vision_encoder,
        projector=projector,
        text_embedding=text_embedding,
        image_token_id=image_token_id,
        pad_token_id=pad_token_id
    )
