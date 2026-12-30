"""E14. Explicit attention for inspection. See NOTICE.md for attribution."""
import torch
from torch import nn
import torch.nn.functional as F


def _scores_fp32(query, key):
    """Promote *before* multiplication. Keep float64 for gradient checks."""
    with torch.autocast(query.device.type, enabled=False):
        if query.dtype in (torch.float16, torch.bfloat16):
            query, key = query.float(), key.float()
        return query @ key.transpose(-2, -1)


def _check(q, k, v):
    if any(x.ndim != 4 for x in (q, k, v)):
        raise ValueError("each input needs four axes [batch, head, time, width]")
    if q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3]:
        raise ValueError("match batches, heads and the number of keys and values")
    if q.size(-1) != k.size(-1) or min(q.size(-1), v.size(-1)) == 0:
        raise ValueError("match Q/K widths and use positive feature dimensions")
    if q.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        raise ValueError("use floating point features")
    if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Q, K and V need one device and one dtype")


def _combine(scores, attn_mask, is_causal):
    n, m = scores.shape[-2:]
    if attn_mask is not None:
        if attn_mask.device != scores.device:
            raise ValueError("place mask on the input device")
        try:
            mask = attn_mask.expand_as(scores)
        except RuntimeError as exc:
            raise ValueError("mask must broadcast to [B,H,N,M]") from exc
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        elif mask.is_floating_point():
            if (attn_mask.isnan() | attn_mask.isposinf()).any():
                raise ValueError("a bias can be finite or -inf")
            # Convert before broadcast to avoid copying the expanded view.
            bias = attn_mask.to(scores.dtype)
            if (attn_mask.isfinite() & ~bias.isfinite()).any():
                raise ValueError("finite bias overflowed in the score dtype")
            combined = scores + bias
            if (scores.isfinite() & bias.isfinite() & ~combined.isfinite()).any():
                raise ValueError("additive bias overflowed the score")
            scores = combined
        else:
            raise ValueError("use a floating bias or a boolean visibility mask")
    if is_causal:
        future = torch.ones((n, m), device=scores.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
    return scores


class ScaledDotProductAttention(nn.Module):
    """Return the context and the actual coefficients used to read V."""

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                attn_mask: torch.Tensor | None = None, is_causal: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor]:
        _check(query, key, value)
        with torch.autocast(query.device.type, enabled=False):
            scores = _scores_fp32(query, key) / (query.size(-1) ** 0.5)
            if not scores.isfinite().all():
                raise ValueError("nonfinite dot product")
            scores = _combine(scores, attn_mask, is_causal)
            # Never pass a row of only -inf through softmax, even in backward.
            empty = scores.isneginf().all(dim=-1, keepdim=True)
            probs = F.softmax(scores.masked_fill(empty, 0.), dim=-1)
            weights = self.dropout(probs.masked_fill(empty, 0.)).to(value.dtype)
            return weights @ value, weights


def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor,
                                 value: torch.Tensor, attn_mask: torch.Tensor | None = None,
                                 dropout_p: float = 0.0, is_causal: bool = False,
                                 training: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    op = ScaledDotProductAttention(dropout_p).train(training)
    return op(query, key, value, attn_mask, is_causal)
