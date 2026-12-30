"""
Solution for Q96: Multi-Resolution Vision Encoder

Reference implementation of multi-scale vision encoding with intelligent fusion.
Supports multiple fusion strategies and handles varying resolutions efficiently.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from enum import Enum


class FusionMode(Enum):
    """Fusion strategies for multi-resolution features."""
    ATTENTION = "attention"
    CONCAT = "concat"
    AVERAGE = "average"
    HIERARCHICAL = "hierarchical"


class MultiResolutionVisionEncoder(nn.Module):
    """
    Multi-resolution vision encoder with configurable fusion strategy.
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        feature_dim: int,
        target_num_tokens: int = 256,
        fusion_mode: str = "attention"
    ):
        """
        Args:
            vision_encoder: Base vision encoder (e.g., ViT)
            feature_dim: Dimension of vision features
            target_num_tokens: Target number of tokens after alignment
            fusion_mode: How to fuse multi-scale features
        """
        super().__init__()
        self.vision_encoder = vision_encoder
        self.feature_dim = feature_dim
        self.target_num_tokens = target_num_tokens
        self.fusion_mode = FusionMode(fusion_mode)

        # Fusion-specific layers
        if self.fusion_mode == FusionMode.ATTENTION:
            # Gate network for computing attention weights
            self.gate_network = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 4),
                nn.ReLU(),
                nn.Linear(feature_dim // 4, 1)
            )

        elif self.fusion_mode == FusionMode.CONCAT:
            # Will be dynamically created based on number of resolutions
            self.projection = nn.LazyLinear(feature_dim)
            self.more_scales = nn.ModuleDict()

        elif self.fusion_mode == FusionMode.HIERARCHICAL:
            # Pairwise fusion layers
            self.fusion_layers = nn.ModuleList()

    @staticmethod
    def _align_features(
        features: torch.Tensor,
        target_num_tokens: int,
        content: Optional[Tuple[slice, slice]] = None,
    ) -> torch.Tensor:
        """
        Align features to target number of tokens using adaptive pooling.

        Args:
            features: (B, N, d) features
            target_num_tokens: Target N
            content: Patch rows and columns intersecting the resized image.

        Returns:
            aligned: (B, target_N, d)
        """
        B, N, d = features.shape

        if target_num_tokens < 1 or N < 1:
            raise ValueError("positive token counts required")
        if content is None and N == target_num_tokens:
            return features

        # Reshape to 2D grid for spatial pooling
        grid_size = math.isqrt(N)
        if grid_size * grid_size != N:
            # Not a perfect square, use linear interpolation
            return F.interpolate(
                features.transpose(1, 2).unsqueeze(-1),  # (B, d, N, 1)
                size=(target_num_tokens, 1),
                mode='bilinear',
                align_corners=False
            ).squeeze(-1).transpose(1, 2)  # (B, target_N, d)

        # Reshape to 2D spatial
        features_2d = features.transpose(1, 2).reshape(B, d, grid_size, grid_size)
        if content is not None:
            # Keep the rectangular layout until pooling, even if N equals target N.
            features_2d = features_2d[:, :, content[0], content[1]]

        # Adaptive pooling to target grid size
        # Use a factor pair, not floor(sqrt(target)) twice. A strip
        # for a prime target would lose a spatial axis, so pool in 1D.
        rows = math.isqrt(target_num_tokens)
        while target_num_tokens % rows:
            rows -= 1
        if rows == 1 and target_num_tokens > 1:
            return F.adaptive_avg_pool1d(features_2d.flatten(2), target_num_tokens).transpose(1, 2)
        pooled = F.adaptive_avg_pool2d(features_2d, (rows, target_num_tokens // rows))

        # Reshape back to sequence
        aligned = pooled.reshape(B, d, -1).transpose(1, 2)  # (B, target_N, d)

        return aligned

    def _fuse_attention(
        self,
        features_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Fuse features using attention-based weighting.

        Args:
            features_list: List of K tensors, each (B, N, d)

        Returns:
            fused: (B, N, d)
        """
        B, N, d = features_list[0].shape
        K = len(features_list)

        # Compute global features for each resolution
        global_features = []
        for features in features_list:
            global_feat = features.mean(dim=1)  # (B, d)
            global_features.append(global_feat)

        # Compute attention scores
        scores = []
        for global_feat in global_features:
            score = self.gate_network(global_feat)  # (B, 1)
            scores.append(score)

        scores = torch.stack(scores, dim=1)  # (B, K, 1)
        weights = F.softmax(scores, dim=1)  # (B, K, 1)

        # Weighted sum of features
        fused = torch.zeros(B, N, d, device=features_list[0].device, dtype=features_list[0].dtype)
        for i, features in enumerate(features_list):
            fused += weights[:, i:i+1, :] * features

        return fused

    def _fuse_concat(
        self,
        features_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Fuse features by concatenation and projection.

        Args:
            features_list: List of K tensors, each (B, N, d)

        Returns:
            fused: (B, N, d)
        """
        # Concatenate along feature dimension
        concat_features = torch.cat(features_list, dim=-1)  # (B, N, K*d)

        width = concat_features.shape[-1]
        layer = self.projection
        if not isinstance(layer, nn.LazyLinear) and layer.in_features != width:
            key = str(width)
            if key not in self.more_scales:
                self.more_scales[key] = nn.Linear(width, self.feature_dim).to(concat_features)
            layer = self.more_scales[key]
        fused = layer(concat_features)
        return fused

    def _fuse_average(
        self,
        features_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Fuse features by simple averaging.

        Args:
            features_list: List of K tensors, each (B, N, d)

        Returns:
            fused: (B, N, d)
        """
        stacked = torch.stack(features_list, dim=0)  # (K, B, N, d)
        fused = stacked.mean(dim=0)  # (B, N, d)
        return fused

    def _fuse_hierarchical(
        self,
        features_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Fuse features hierarchically from low to high resolution.

        Args:
            features_list: List of K tensors, each (B, N, d)

        Returns:
            fused: (B, N, d)
        """
        # Create fusion layers if needed
        K = len(features_list)
        while len(self.fusion_layers) < K - 1:
            self.fusion_layers.append(
                nn.Sequential(
                    nn.Linear(self.feature_dim * 2, self.feature_dim),
                    nn.GELU(),
                    nn.Linear(self.feature_dim, self.feature_dim)
                ).to(features_list[0])
            )

        # Start with lowest resolution
        fused = features_list[0]

        # Progressively fuse higher resolutions
        for i in range(1, K):
            concat = torch.cat([fused, features_list[i]], dim=-1)  # (B, N, 2d)
            fused = self.fusion_layers[i-1](concat)  # (B, N, d)

        return fused

    @classmethod
    def _encode_scales(
        cls, images: torch.Tensor, resolutions: List[int],
        vision_encoder: nn.Module, target_num_tokens: int,
    ) -> List[torch.Tensor]:
        """Letterbox each scale and pool only patches overlapping image pixels."""
        H, W = images.shape[-2:]
        if min(H, W) < 1:
            raise ValueError("image height and width must be positive")
        if not resolutions or any(type(x) is not int or x < 1 for x in resolutions):
            raise ValueError("at least one positive integer resolution required")
        if type(target_num_tokens) is not int or target_num_tokens < 1:
            raise ValueError("expected a positive integer target")
        if isinstance(vision_encoder, SimpleViTEncoder) and any(
                r % vision_encoder.patch_size for r in resolutions):
            raise ValueError("resolution must be a multiple of the patch width")
        aligned = []
        longest = max(H, W)
        for resolution in resolutions:
            r = int(resolution)
            # Round to the nearest pixel, keeping even the thinnest strip visible.
            h = max(1, (r * H + longest // 2) // longest)
            w = max(1, (r * W + longest // 2) // longest)
            resized = F.interpolate(images, (h, w), mode="bilinear", align_corners=False)
            top, left = (r - h) // 2, (r - w) // 2
            if h != r or w != r:
                resized = F.pad(resized, (left, r - w - left, top, r - h - top))
            features = vision_encoder(resized)
            content = None
            if h != r or w != r:
                # The task specifies a row-major grid of non-overlapping patches.
                # Geometry, not pixel values, distinguishes padding from black images.
                n = features.shape[1]
                side = math.isqrt(n)
                if side == 0 or side * side != n or r % side:
                    raise ValueError("padded images require a square grid of equal-sized patch tokens")
                p = r // side
                content = (
                    slice(top // p, (top + h + p - 1) // p),
                    slice(left // p, (left + w + p - 1) // p),
                )
            aligned.append(cls._align_features(features, target_num_tokens, content))
        return aligned

    def _fuse(self, multi_scale_features: List[torch.Tensor]) -> torch.Tensor:
        if self.fusion_mode == FusionMode.ATTENTION:
            fused = self._fuse_attention(multi_scale_features)
        elif self.fusion_mode == FusionMode.CONCAT:
            fused = self._fuse_concat(multi_scale_features)
        elif self.fusion_mode == FusionMode.AVERAGE:
            fused = self._fuse_average(multi_scale_features)
        elif self.fusion_mode == FusionMode.HIERARCHICAL:
            fused = self._fuse_hierarchical(multi_scale_features)
        else:
            raise ValueError(f"Unknown fusion mode: {self.fusion_mode}")

        return fused

    def forward(
        self,
        images: torch.Tensor,
        resolutions: List[int]
    ) -> torch.Tensor:
        """Encode (B, C, H, W) images into (B, target_num_tokens, feature_dim)."""
        aligned = self._encode_scales(images, resolutions, self.vision_encoder, self.target_num_tokens)
        return self._fuse(aligned)


class SimpleViTEncoder(nn.Module):
    """Simplified ViT encoder for testing."""

    def __init__(self, feature_dim: int = 768, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.feature_dim = feature_dim

        # Simplified patch embedding
        self.patch_embed = nn.Conv2d(
            3, feature_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W)

        Returns:
            features: (B, N, d) where N = (H/p) * (W/p)
        """
        # Patch embedding
        patches = self.patch_embed(images)  # (B, d, H/p, W/p)

        # Reshape to sequence
        B, d, h, w = patches.shape
        features = patches.flatten(2).transpose(1, 2)  # (B, N, d)

        return features


def multi_resolution_encode(
    images: torch.Tensor,
    resolutions: List[int],
    vision_encoder: nn.Module,
    fusion_mode: str = "attention",
    target_num_tokens: int = 256
) -> torch.Tensor:
    """
    Functional interface for multi-resolution encoding.

    Args:
        images: (B, C, H, W) input images
        resolutions: List of resolutions [224, 336, 512]
        vision_encoder: Vision encoder module
        fusion_mode: Fusion strategy
        target_num_tokens: Target number of output tokens

    Returns:
        fused_features: (B, target_num_tokens, feature_dim)
    """
    # Infer width from a requested scale. A raw probe may be smaller than one patch.
    aligned = MultiResolutionVisionEncoder._encode_scales(
        images, resolutions, vision_encoder, target_num_tokens
    )
    feature_dim = aligned[0].shape[-1]

    # Create multi-resolution encoder
    encoder = MultiResolutionVisionEncoder(
        vision_encoder=vision_encoder,
        feature_dim=feature_dim,
        target_num_tokens=target_num_tokens,
        fusion_mode=fusion_mode
    )

    # Match the temporary fusion layers to the features without casting the caller's encoder.
    for name, layer in encoder.named_children():
        if name != "vision_encoder":
            layer.to(aligned[0])
    return encoder._fuse(aligned)


def create_multi_resolution_encoder(
    feature_dim: int = 768,
    patch_size: int = 16,
    target_num_tokens: int = 256,
    fusion_mode: str = "attention"
) -> MultiResolutionVisionEncoder:
    """
    Factory function to create complete multi-resolution encoder.

    Args:
        feature_dim: Vision feature dimension
        patch_size: Patch size for ViT
        target_num_tokens: Target tokens after alignment
        fusion_mode: Fusion strategy

    Returns:
        Complete multi-resolution encoder
    """
    vision_encoder = SimpleViTEncoder(feature_dim, patch_size)

    return MultiResolutionVisionEncoder(
        vision_encoder=vision_encoder,
        feature_dim=feature_dim,
        target_num_tokens=target_num_tokens,
        fusion_mode=fusion_mode
    )
