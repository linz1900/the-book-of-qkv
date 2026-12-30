"""
Solution for Q103: Cross-Modal Retrieval
Dual-encoder retrieval with hard negative mining.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def _unit_rows(x):
    """Cosine direction is undefined for a zero vector."""
    if x.ndim != 2 or not x.is_floating_point() or x.shape[1] == 0:
        raise ValueError("expected a floating matrix of embeddings")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    peak = x.detach().abs().amax(-1, keepdim=True)
    if not torch.isfinite(peak).all() or (peak == 0).any():
        raise ValueError("embedding norm must be finite and nonzero")
    x = x / peak
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("embedding norm must be finite and nonzero")
    return x / norm


def _dots(x, y):
    if x.ndim != 2 or y.ndim != 2 or not x.size(1) or x.size(1) != y.size(1):
        raise ValueError("expected matching embedding widths")
    if not x.is_floating_point() or not y.is_floating_point():
        raise ValueError("expected floating features")
    dtype = torch.promote_types(torch.promote_types(x.dtype, y.dtype), torch.float32)
    with torch.autocast(x.device.type, enabled=False):
        scores = x.to(dtype) @ y.to(dtype).T
    if not scores.isfinite().all():
        raise ValueError("nonfinite similarity")
    return scores


def _logits(x, y, temperature):
    z = _dots(x, y) / temperature
    if not z.isfinite().all():
        raise ValueError("temperature caused overflow")
    return z


class CrossModalRetrieval(nn.Module):
    """Dual-encoder retrieval system."""

    def __init__(
        self,
        image_encoder: nn.Module,
        text_encoder: nn.Module,
        temperature: float = 0.07,
        num_hard_negatives: int = 4
    ):
        super().__init__()
        if not (0 < temperature < float("inf")) or type(num_hard_negatives) is not int or num_hard_negatives < 0:
            raise ValueError("expected a positive temperature and nonnegative integer count")
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.temperature = temperature
        self.num_hard_negatives = num_hard_negatives

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to normalized embeddings."""
        embeddings = self.image_encoder(images)
        return _unit_rows(embeddings)

    def encode_texts(self, texts: torch.Tensor) -> torch.Tensor:
        """Encode texts to normalized embeddings."""
        embeddings = self.text_encoder(texts)
        return _unit_rows(embeddings)

    def compute_similarity(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute pairwise similarity matrix.

        Args:
            image_embeds: (N, d) normalized
            text_embeds: (M, d) normalized

        Returns:
            similarity: (N, M)
        """
        return _logits(image_embeds, text_embeds, self.temperature)

    def mine_hard_negatives(
        self,
        similarity: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Mine hard negatives (highest similarity incorrect pairs).

        Args:
            similarity: (B, B) similarity matrix
            labels: (B,) labels (diagonal should match)

        Returns:
            hard_neg_mask: (B, B) mask of hard negatives
        """
        B = similarity.shape[0]
        device = similarity.device

        # Mask out positives (diagonal)
        if similarity.shape != (B,B) or labels.shape != (B,):
            raise ValueError("one positive column index per row")
        if labels.dtype not in (torch.int32, torch.int64) or ((labels < 0) | (labels >= B)).any():
            raise ValueError("expected valid integer target indices")
        if not similarity.is_floating_point() or not similarity.isfinite().all():
            raise ValueError("expected finite scores before masking")
        positive_mask = torch.zeros_like(similarity,dtype=torch.bool)
        positive_mask.scatter_(1,labels.to(device=device,dtype=torch.long)[:,None],True)
        similarity_negatives = similarity.clone()
        similarity_negatives[positive_mask] = -float('inf')

        # Get top-k hardest negatives per sample
        _, hard_indices = torch.topk(similarity_negatives, min(self.num_hard_negatives, max(0, B-1)), dim=1)

        # Create mask
        hard_neg_mask = torch.zeros(B, B, device=device).bool()
        hard_neg_mask.scatter_(1, hard_indices, True)

        return hard_neg_mask

    def compute_retrieval_loss(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute contrastive loss with hard negatives.

        Args:
            image_embeds: (B, d)
            text_embeds: (B, d)

        Returns:
            loss: Scalar loss
            metrics: Dict of metrics
        """
        if image_embeds.ndim != 2 or text_embeds.ndim != 2:
            raise ValueError("two matrices required")
        B = image_embeds.shape[0]

        # Compute similarity
        similarity = self.compute_similarity(image_embeds, text_embeds)  # (B, B)

        if not B or similarity.shape != (B,B):
            raise ValueError("one nonempty aligned pair per batch row required")
        labels = torch.arange(B, device=similarity.device)
        def direction(scores):
            keep = self.mine_hard_negatives(scores, labels)
            keep.fill_diagonal_(True)
            selected = scores.masked_fill(~keep, -torch.inf)
            return F.cross_entropy(selected, labels)
        loss_i2t = direction(similarity)
        loss_t2i = direction(similarity.T)

        # Total loss
        loss = (loss_i2t + loss_t2i) / 2.0

        metrics = {
            'loss': loss.item(),
            'i2t_loss': loss_i2t.item(),
            't2i_loss': loss_t2i.item()
        }

        # Rank all candidates, independently of the training subset.
        # Stable sorting breaks ties in index order.
        with torch.no_grad():
            for name, scores in (("i2t",similarity),("t2i",similarity.T)):
                rank = scores.argsort(dim=1,descending=True,stable=True)
                for k in (1,5,10):
                    hit = (rank[:,:k] == labels[:,None]).any(dim=1)
                    metrics[f"{name}_R@{k}"] = hit.float().mean().item()
        return loss, metrics

    def retrieve(
        self,
        query_embeds: torch.Tensor,
        candidate_embeds: torch.Tensor,
        top_k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve top-k candidates for queries.

        Args:
            query_embeds: (N, d) query embeddings
            candidate_embeds: (M, d) candidate embeddings
            top_k: Number of results to return

        Returns:
            indices: (N, top_k) indices of top candidates
            scores: (N, top_k) similarity scores
        """
        similarity = _dots(query_embeds, candidate_embeds)  # (N, M)
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be nonnegative")
        indices = similarity.argsort(dim=1, descending=True, stable=True)[:, :top_k]
        scores = similarity.gather(1, indices)
        return indices, scores


def cross_modal_retrieval_loss(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    temperature: float = 0.07
) -> torch.Tensor:
    """
    Simplified contrastive loss for retrieval.

    Args:
        image_features: (B, d) normalized
        text_features: (B, d) normalized
        temperature: Temperature parameter

    Returns:
        loss: Contrastive loss
    """
    if not (0 < temperature < float("inf")) or image_features.ndim != 2 or image_features.shape != text_features.shape or image_features.size(0)==0:
        raise ValueError("check temperature and paired input shapes")
    B = image_features.shape[0]
    similarity = _logits(image_features, text_features, temperature)

    labels = torch.arange(B, device=similarity.device)
    loss_i2t = F.cross_entropy(similarity, labels)
    loss_t2i = F.cross_entropy(similarity.T, labels)

    return (loss_i2t + loss_t2i) / 2.0
