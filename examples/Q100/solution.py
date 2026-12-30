"""Solution for Q100: 3D Point Cloud Encoder"""
import torch
import torch.nn as nn

class PointCloudEncoder(nn.Module):
    """PointNet-style encoder for 3D point clouds."""

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )
        self.global_proj = nn.Linear(256, output_dim)

    @staticmethod
    def normalize_points(point_cloud, valid=None):
        if (point_cloud.ndim != 3 or point_cloud.size(-1) != 3
                or not point_cloud.is_floating_point() or not point_cloud.numel()):
            raise ValueError("expected floating-point [B,N,3] points")
        if valid is None:
            valid = torch.ones(point_cloud.shape[:2], device=point_cloud.device,
                               dtype=torch.bool)
        if (valid.dtype != torch.bool or valid.shape != point_cloud.shape[:2]
                or valid.device != point_cloud.device or not valid.any(1).all()):
            raise ValueError("expected one or more valid points per example")
        # Drop invalid values before computing either mean or radius.
        keep = valid[..., None]
        clean = point_cloud.masked_fill(~keep, 0.).double()
        if not torch.isfinite(clean).all():
            raise ValueError("nonfinite point")
        # Scaling every point by the same positive number leaves the
        # normalized result unchanged. Bound magnitudes before squaring.
        extent = clean.abs().amax(dim=(1, 2), keepdim=True)
        clean = clean / torch.where(extent == 0, torch.ones_like(extent), extent)
        # Subtract a valid anchor first. Identical values then give
        # exactly zero offsets, even for a non-power-of-two point count.
        first = valid.to(torch.int64).argmax(1)
        anchor = clean[torch.arange(len(clean), device=clean.device), first]
        clean = (clean - anchor[:, None, :]).masked_fill(~keep, 0.)
        centroid = clean.sum(1, keepdim=True) / keep.sum(1, keepdim=True)
        centered = (clean - centroid).masked_fill(~keep, 0.)
        # Centering can leave tiny differences after removing a huge common shift.
        spread = centered.abs().amax(dim=(1, 2), keepdim=True)
        centered = centered / torch.where(spread == 0, torch.ones_like(spread), spread)
        scale = centered.norm(dim=2, keepdim=True).amax(dim=1, keepdim=True)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return (centered / scale).to(point_cloud.dtype), valid

    def forward(self, point_cloud: torch.Tensor, valid=None) -> torch.Tensor:
        """
        Args:
            point_cloud: (B, N, 3) point coordinates
        Returns:
            embeddings: (B, output_dim)
        """
        pc_normalized, valid = self.normalize_points(point_cloud, valid)

        # Point-wise features
        features = self.mlp(pc_normalized)  # (B, N, 256)

        # Global pooling (permutation invariant)
        global_feat = features.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)  # (B, 256)

        # Project to output dim
        output = self.global_proj(global_feat)  # (B, output_dim)

        return output
