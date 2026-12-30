"""
Solution for E87: Vision-Language Alignment Loss
Dual-objective loss combining contrastive and generative objectives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _directional_loss(scores: torch.Tensor, k: int | None) -> torch.Tensor:
    """Rows are queries. Keep their paired target even if its score is low."""
    batch = scores.size(0)
    labels = torch.arange(batch, device=scores.device)
    if k is None or k >= batch - 1:
        return F.cross_entropy(scores, labels)

    # Mask before ranking. The top-k values stay connected to autograd.
    is_pair = torch.eye(batch, dtype=torch.bool, device=scores.device)
    negatives = scores.masked_fill(is_pair, -torch.inf).topk(k, dim=1).values
    candidates = torch.cat((scores.diagonal()[:, None], negatives), dim=1)
    return F.cross_entropy(candidates, torch.zeros_like(labels))


def vision_language_alignment_loss(
    vision_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    caption_logits: torch.Tensor,
    caption_labels: torch.Tensor,
    caption_mask: torch.Tensor,
    temperature: float = 0.07,
    lambda_contrastive: float = 1.0,
    lambda_caption: float = 1.0,
    *,
    hard_negative_k: int | None = None,
    caption_reduction: str = "token_mean",
) -> tuple[torch.Tensor, dict]:
    """
    Compute dual-objective alignment loss.

    Args:
        vision_embeddings: (B, d) normalized vision features
        text_embeddings: (B, d) normalized text features
        caption_logits: (B, T, vocab_size) captioning predictions
        caption_labels: (B, T) aligned target tokens, with -100 ignored
        caption_mask: (B, T) binary mask for valid positions
        temperature: Contrastive loss temperature
        lambda_contrastive: Weight for contrastive loss
        lambda_caption: Weight for caption loss
        hard_negative_k: Keep up to this many highest-scoring non-pairs
            per query, independently in each direction. None keeps all.
        caption_reduction: Divide the sum of valid token losses by the
            number of valid tokens ("token_mean") or by B ("batch_mean").

    Returns:
        total_loss: Combined loss
        loss_dict: Individual loss components
    """
    if any(not isinstance(x,(int,float)) or not -float("inf") < x < float("inf")
           for x in (lambda_contrastive,lambda_caption)):
        raise ValueError("finite task weights required")
    if not (0 < temperature < float("inf")):
        raise ValueError("temperature must be finite and positive")
    if hard_negative_k is not None and (
        type(hard_negative_k) is not int or hard_negative_k <= 0
    ):
        raise ValueError("hard_negative_k must be a positive integer or None")
    if caption_reduction not in ("token_mean", "batch_mean"):
        raise ValueError("caption_reduction must be 'token_mean' or 'batch_mean'")
    if (vision_embeddings.ndim != 2 or not vision_embeddings.numel()
            or text_embeddings.shape != vision_embeddings.shape):
        raise ValueError("one matched text per image is required")
    B = vision_embeddings.size(0)
    if (caption_logits.ndim != 3 or not caption_logits.size(-1)
            or caption_labels.shape != caption_logits.shape[:2]
            or caption_logits.size(0) != B or caption_labels.shape != caption_mask.shape
            or not ((caption_mask == 0) | (caption_mask == 1)).all()):
        raise ValueError("expected aligned caption labels and binary mask")

    # Keep temperature scaling and loss reductions in at least float32.
    similarity = vision_embeddings @ text_embeddings.T
    if similarity.dtype in (torch.float16, torch.bfloat16):
        similarity = similarity.float()
    similarity = similarity / temperature
    if not torch.isfinite(similarity).all():
        raise ValueError("nonfinite logits after temperature scaling")
    loss_i2t = _directional_loss(similarity, hard_negative_k)
    loss_t2i = _directional_loss(similarity.T, hard_negative_k)
    contrastive_loss = (loss_i2t + loss_t2i) / 2.0

    # Caption loss (language modeling)
    # Gather valid rows before cross entropy, including when a masked
    # placeholder is outside the vocabulary. An empty sum stays differentiable.
    if caption_labels.dtype not in (torch.int32,torch.int64):
        raise ValueError("caption labels must be int32 or int64")
    caption_labels=caption_labels.long()
    live = caption_mask.bool() & (caption_labels != -100)
    if ((caption_labels[live] < 0) | (caption_labels[live] >= caption_logits.shape[-1])).any():
        raise ValueError("invalid active caption label")
    selected = caption_logits[live]
    if not torch.isfinite(selected).all(): raise ValueError("nonfinite active caption scores")
    if selected.dtype in (torch.float16, torch.bfloat16):
        selected = selected.float()
    if selected.size(0):
        denominator = selected.size(0) if caption_reduction == "token_mean" else B
        masked_caption_loss = F.cross_entropy(
            selected, caption_labels[live], reduction="sum"
        ) / denominator
    else:
        masked_caption_loss = selected.sum()

    # Combined loss
    total_loss = lambda_contrastive * contrastive_loss + lambda_caption * masked_caption_loss

    loss_dict = {
        'total_loss': total_loss.item(),
        'contrastive_loss': contrastive_loss.item(),
        'i2t_loss': loss_i2t.item(),
        't2i_loss': loss_t2i.item(),
        'caption_loss': masked_caption_loss.item()
    }

    return total_loss, loss_dict


class VisionLanguageAlignmentLoss(nn.Module):
    """Module wrapper for alignment loss."""

    def __init__(
        self,
        temperature: float = 0.07,
        lambda_contrastive: float = 1.0,
        lambda_caption: float = 1.0,
        *,
        hard_negative_k: int | None = None,
        caption_reduction: str = "token_mean",
    ):
        super().__init__()
        self.temperature = temperature
        self.lambda_contrastive = lambda_contrastive
        self.lambda_caption = lambda_caption
        self.hard_negative_k = hard_negative_k
        self.caption_reduction = caption_reduction

    def forward(
        self,
        vision_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        caption_logits: torch.Tensor,
        caption_labels: torch.Tensor,
        caption_mask: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        return vision_language_alignment_loss(
            vision_embeddings,
            text_embeddings,
            caption_logits,
            caption_labels,
            caption_mask,
            self.temperature,
            self.lambda_contrastive,
            self.lambda_caption,
            hard_negative_k=self.hard_negative_k,
            caption_reduction=self.caption_reduction,
        )


def scaled_alignment_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> None:
    """Train on a single batch, with no accumulation across calls.

    Pass the differentiable total after leaving the autocast context.
    Reuse one GradScaler across batches so its scale can adapt.
    """
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)  # An enabled scaler skips a non-finite update.
    scaler.update()
