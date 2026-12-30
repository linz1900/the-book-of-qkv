"""
Solution for E108: Audio-Visual Fusion
Cross-modal attention between audio and video streams.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioVisualFusion(nn.Module):
    """Cross-modal fusion between audio and video."""

    def __init__(
        self,
        audio_dim: int,
        video_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        fusion_mode: str = "concat"
    ):
        super().__init__()
        if fusion_mode not in {"concat", "add", "gated", "aligned_concat"}:
            raise ValueError("unknown fusion mode")
        self.fusion_mode = fusion_mode

        # Project to common dimension
        if (any(type(x) is not int or x <= 0 for x in (audio_dim,video_dim,hidden_dim,num_heads))
            or hidden_dim % num_heads):
            raise ValueError("positive dimensions and whole heads required")
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.video_proj = nn.Linear(video_dim, hidden_dim)

        # Cross-modal attention
        self.audio_to_video_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.video_to_audio_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        # Fusion layer
        if fusion_mode == "aligned_concat":
            self.fusion_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        elif fusion_mode == "gated":
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid()
            )

    def forward(
        self,
        audio_features: torch.Tensor,
        video_features: torch.Tensor,
        audio_mask: torch.Tensor = None,
        video_mask: torch.Tensor = None,
        *,
        audio_times=None,
        video_times=None,
        radius=None,
        return_mask=False,
    ):
        """Mask convention: True means valid. Times and radius share one unit.

        Supply both timestamp matrices and a radius for bounded attention.
        Without timestamps, use global attention and pool valid positions.
        concat preserves the two time axes in order. Other modes use audio time.
        Empty attention windows contribute zero and have a false output mask.
        """
        a, v = audio_features, video_features
        if (a.ndim != 3 or v.ndim != 3 or a.size(0) != v.size(0)
                or not a.numel() or not v.numel() or a.device != v.device
                or a.size(-1) != self.audio_proj.in_features
                or v.size(-1) != self.video_proj.in_features):
            raise ValueError("provide aligned nonempty batches and feature widths")

        def validity(x, mask):
            if mask is None:
                return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            if (mask.shape != x.shape[:2] or mask.device != x.device
                    or not ((mask == 0) | (mask == 1)).all()):
                raise ValueError("expected a binary mask per stream")
            return mask.bool()

        am, vm = validity(a, audio_mask), validity(v, video_mask)
        a = self.audio_proj(a.masked_fill(~am[..., None], 0.))
        v = self.video_proj(v.masked_fill(~vm[..., None], 0.))
        links = am.unsqueeze(-1) & vm.unsqueeze(1)
        timed = audio_times is not None or video_times is not None or radius is not None
        if timed:
            import math
            if (audio_times is None or video_times is None or radius is None
                    or not math.isfinite(radius) or radius < 0):
                raise ValueError("need both time arrays and a nonnegative radius")
            t = torch.as_tensor(audio_times, device=a.device, dtype=torch.float64)
            u = torch.as_tensor(video_times, device=v.device, dtype=torch.float64)
            if (t.shape != am.shape or u.shape != vm.shape
                    or not torch.isfinite(t[am]).all() or not torch.isfinite(u[vm]).all()):
                raise ValueError("need finite timestamps on valid positions")
            distance = (t[:, :, None] - u[:, None, :]).abs()
            links = links & (distance <= radius)

        def attend(layer, q, memory, allowed):
            live = allowed.any(-1)
            # Temporarily unblock all keys on an empty row, then zero it.
            blocked = (~allowed & live[..., None]).repeat_interleave(layer.num_heads, 0)
            x, _ = layer(q, memory, memory, attn_mask=blocked, need_weights=False)
            return x.masked_fill(~live[..., None], 0.), live

        a_out, a_ok = attend(self.audio_to_video_attn, a, v, links)
        v_out, v_ok = attend(self.video_to_audio_attn, v, a, links.transpose(1,2))
        if self.fusion_mode == "concat":
            out = torch.cat([a_out, v_out], dim=1)
            valid = torch.cat([a_ok, v_ok], dim=1)
            return (out, valid) if return_mask else out

        if timed:
            # Nearest admissible video time. Ties use the first input index.
            nearest = distance.masked_fill(~links, torch.inf).argmin(-1)
            aligned = v_out.gather(1, nearest.unsqueeze(-1).expand_as(a_out))
        else:
            aligned = torch.zeros_like(a_out)
            for i in range(len(a_out)):
                count = int(a_ok[i].sum())
                if count:
                    compact = v_out[i, v_ok[i]].transpose(0,1)
                    aligned[i, a_ok[i]] = F.adaptive_avg_pool1d(compact, count).T

        if self.fusion_mode == "add":
            out = a_out + aligned
        elif self.fusion_mode == "aligned_concat":
            out = self.fusion_proj(torch.cat([a_out, aligned], dim=-1))
        else:
            gate = self.gate(torch.cat([a_out, aligned], dim=-1))
            out = gate * a_out + (1 - gate) * aligned
        out = out.masked_fill(~a_ok[..., None], 0.)
        return (out, a_ok) if return_mask else out


def audio_visual_fusion(
    audio_features: torch.Tensor,
    video_features: torch.Tensor,
    audio_dim: int,
    video_dim: int,
    fusion_mode: str = "concat",
    **kwargs
):
    """Functional interface for audio-visual fusion."""
    fusion_module = AudioVisualFusion(audio_dim, video_dim, fusion_mode=fusion_mode)
    return fusion_module.to(audio_features)(audio_features, video_features, **kwargs)
