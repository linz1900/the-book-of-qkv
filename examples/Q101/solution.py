"""Solution for Q101: Temporal Video Modeling"""
import torch
import torch.nn as nn

class TemporalVideoEncoder(nn.Module):
    """3D CNN with temporal attention for videos."""

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.conv3d = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.ReLU()
        )
        self.temporal_attn = nn.MultiheadAttention(256, num_heads=8, batch_first=True)
        self.proj = nn.Linear(256, output_dim)

    def forward(self, video: torch.Tensor, lengths=None, *, return_mask=False):
        """
        Args:
            video: (B, T, C, H, W)
        Returns:
            features: (B, T', output_dim)
        """
        if (video.ndim != 5 or video.size(2) != 3 or not video.numel()
                or not video.is_floating_point()):
            raise ValueError("expected nonempty floating-point [B,T,3,H,W]")
        B, T, C, H, W = video.shape
        if lengths is None:
            lengths = torch.full((B,), T, dtype=torch.long, device=video.device)
        lengths = torch.as_tensor(lengths, device=video.device)
        if (lengths.shape != (B,) or lengths.dtype not in (torch.int32, torch.int64)
                or (lengths <= 0).any() or (lengths > T).any()):
            raise ValueError("provide one positive valid prefix length per clip")

        def mask(n):
            return torch.arange(n, device=video.device)[None, :] < lengths[:, None]

        x = video.transpose(1, 2)
        valid = mask(T)
        x = x.masked_fill(~valid[:, None, :, None, None], 0.)
        # Convolution can recreate invalid values near a padded edge.
        for layer in self.conv3d:
            x = layer(x)
            if isinstance(layer, nn.Conv3d):
                # All kernels span 3 frames, with one padding frame on each side.
                stride = layer.stride[0]
                lengths = (lengths + stride - 1) // stride
                valid = mask(x.size(2))
                x = x.masked_fill(~valid[:, None, :, None, None], 0.)

        x = x.mean(dim=(-1, -2)).transpose(1, 2)
        t, d = x.shape[1:]
        offsets = torch.arange(t, device=x.device, dtype=torch.float32)
        channels = torch.arange(0, d, 2, device=x.device, dtype=torch.float32)
        angles = offsets[:, None] * (10000. ** (-channels / d))
        positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        x = (x + positions.to(x.dtype)).masked_fill(~valid[..., None], 0.)
        features, _ = self.temporal_attn(x, x, x, key_padding_mask=~valid,
                                         need_weights=False)
        output = self.proj(features).masked_fill(~valid[..., None], 0.)
        return (output, valid) if return_mask else output
