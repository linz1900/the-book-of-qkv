"""Q42, adapted from JonnesLin/mle-leetcode (4903850), CC BY-SA 4.0.
See ../../editorial/history/Q42.md for packing conventions and changes.
"""
import math
import torch
import torch.nn.functional as F
from typing import Optional, Dict, List
from dataclasses import dataclass
import numpy as np

@dataclass
class PerplexityStats:
    perplexity: Optional[float]
    loss: Optional[float]
    num_tokens: int
    token_perplexities: Optional[torch.Tensor] = None
    sequence_perplexities: Optional[List[Optional[float]]] = None

class PerplexityCalculator:
    def __init__(
        self,
        ignore_index: int = -100,
        reduction: str = "mean"
    ):
        self.ignore_index = ignore_index
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be none, sum or mean")
        self.reduction = reduction

    def compute(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        return_per_token: bool = False,
        return_per_sequence: bool = False,
        *,
        document_ids: Optional[torch.Tensor] = None,
    ) -> PerplexityStats:
        """Report mean NLL independently of the compute_loss reduction.

        Labels and document IDs align with the scored logit positions.
        Set return_per_sequence=True to request per-row or per-document PPL.
        """
        nll, valid = self._losses(logits, labels)
        count = int(valid.sum().item())
        mean = self._mean(nll, valid).item() if count else None
        sequence = None
        if return_per_sequence or document_ids is not None:
            grouped = self._group(nll, valid, document_ids)
            if return_per_sequence:
                sequence = grouped
        return PerplexityStats(
            perplexity=self._exp(mean),
            loss=mean,
            num_tokens=count,
            token_perplexities=self._tokens(nll, valid) if return_per_token else None,
            sequence_perplexities=sequence,
        )

    @staticmethod
    def _exp(loss):
        if loss is None:
            return None
        try:
            return math.exp(loss)
        except OverflowError:
            return math.inf

    def _losses(self, logits, labels):
        if logits.ndim != 3 or labels.shape != logits.shape[:2] or logits.size(-1) == 0:
            raise ValueError("Expected logits [B,T,V] with V>0 and labels [B,T]")
        if logits.device != labels.device:
            raise ValueError("Labels and logits must share a device")
        if labels.dtype != torch.long or not logits.is_floating_point():
            raise TypeError("Use int64 labels and floating-point logits")
        valid = labels.ne(self.ignore_index)
        flat = logits.reshape(-1, logits.size(-1))
        if flat.dtype in (torch.float16, torch.bfloat16):
            flat = flat.float()
        if labels.numel() == 0:
            return flat.sum(dim=-1).reshape_as(labels), valid
        # ignore_index alone does not prevent NaN gradients from all -inf logits.
        flat = flat.masked_fill(~valid.reshape(-1, 1), 0.)
        if (torch.isnan(flat).any() or torch.isposinf(flat).any()
                or not torch.isfinite(flat).any(dim=1).all()):
            raise ValueError("each scored row needs a finite logit and no NaN or +inf")
        nll = F.cross_entropy(
            flat, labels.reshape(-1), ignore_index=self.ignore_index, reduction="none"
        ).reshape_as(labels)
        return nll, valid

    def compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Preserve the flat 'none' output. Empty reductions have zero gradient."""
        nll, valid = self._losses(logits, labels)
        if self.reduction == "none":
            return nll.reshape(-1)
        if self.reduction == "sum":
            return nll.sum()
        return self._mean(nll, valid).to(nll.dtype)

    @staticmethod
    def _mean(nll, valid):
        # A finite average need not have a representable numerator.
        values = nll.double()
        if not values.numel():
            return values.sum()
        peak = values.detach().amax()
        scale = torch.where(torch.isfinite(peak), peak.clamp_min(1), 1.)
        return ((values / scale).sum() / valid.sum().clamp_min(1)) * scale

    @staticmethod
    def _tokens(nll, valid):
        return nll.double().exp().masked_fill(~valid, 0.0)

    def compute_per_token_perplexity(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        return self._tokens(*self._losses(logits, labels))

    def _group(self, nll, valid, document_ids):
        if document_ids is None:
            sums = nll.double().sum(dim=1)
            counts = valid.sum(dim=1)
        else:
            if document_ids.shape != valid.shape or document_ids.device != valid.device:
                raise ValueError("document_ids must match label shape and device")
            if document_ids.dtype != torch.long:
                raise TypeError("document_ids must have dtype int64")
            if ((document_ids < -1) | (valid & (document_ids == -1))).any():
                raise ValueError("Use -1 only for ignored positions, otherwise IDs >= 0")
            # Group by (batch row, ID), in first-occurrence order within each row.
            present = document_ids >= 0
            locations = present.nonzero(as_tuple=False)
            if locations.numel() == 0:
                return []
            keys = torch.stack((locations[:, 0], document_ids[present]), dim=1)
            groups, inverse = torch.unique(keys, dim=0, return_inverse=True)
            size = groups.size(0)
            seq = torch.arange(inverse.numel(), device=nll.device)
            first = seq.new_full((size,), inverse.numel())
            first.scatter_reduce_(0, inverse, seq, reduce="amin")
            order = first.argsort()
            sums = nll.new_zeros(size, dtype=torch.float64)
            counts = seq.new_zeros(size)
            sums.scatter_add_(0, inverse, nll[present].double())
            counts.scatter_add_(0, inverse, valid[present].long())
            sums, counts = sums[order], counts[order]
        return [self._exp(s / n) if n else None
                for s, n in zip(sums.tolist(), counts.tolist())]

    def compute_per_sequence_perplexity(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        document_ids: Optional[torch.Tensor] = None,
    ) -> List[Optional[float]]:
        return self._group(*self._losses(logits, labels), document_ids)

    def aggregate_batches(self, batches: List[PerplexityStats]) -> PerplexityStats:
        """Recover a corpus score by weighting mean log losses by token counts."""
        count = sum(batch.num_tokens for batch in batches)
        active = [b for b in batches if b.num_tokens]
        mean = None
        if active:
            peak = max(1., max(b.loss for b in active))
            if math.isinf(peak):
                mean = math.inf
            else:
                mass = math.fsum((b.loss / peak) * b.num_tokens for b in active)
                mean = (mass / count) * peak
        return PerplexityStats(self._exp(mean), mean, count)

    def aggregate_statistics(
        self,
        perplexities: List[Optional[float]]
    ) -> Dict[str, float]:
        if not perplexities:
            return {}

        present = [p for p in perplexities if p is not None]
        if not present:
            return {}
        if any(np.isnan(p) for p in present):
            raise ValueError("NaN in sequence perplexities")
        valid_ppls = [p for p in present if np.isfinite(p)]

        if not valid_ppls:
            return {"all_inf": True}

        valid_ppls = np.asarray(valid_ppls, dtype=np.float64)
        # Summing large entries or squaring deviations may overflow FP64.
        scale = float(np.max(np.abs(valid_ppls))) or 1.0
        scaled = valid_ppls / scale

        return {
            "mean": float(scaled.mean()) * scale,
            "median": float(np.percentile(valid_ppls, 50)),
            "min": float(valid_ppls.min()),
            "max": float(valid_ppls.max()),
            "std": float(scaled.std()) * scale,
            "p25": float(np.percentile(valid_ppls, 25)),
            "p75": float(np.percentile(valid_ppls, 75)),
            "p90": float(np.percentile(valid_ppls, 90)),
            "p95": float(np.percentile(valid_ppls, 95)),
            "count": len(valid_ppls)
        }


def next_token_pairs(logits, raw_labels, document_ids=None, ignore_index=-100):
    """Use once on unshifted windows. Do not reshift pre-aligned labels."""
    if logits.ndim != 3 or raw_labels.shape != logits.shape[:2]:
        raise ValueError("expected [B,T,V] and [B,T]")
    if logits.device != raw_labels.device or raw_labels.dtype != torch.long:
        raise ValueError("use int64 labels on the logits device")
    labels = raw_labels[:, 1:].clone()
    if document_ids is not None:
        if document_ids.shape != raw_labels.shape or document_ids.dtype != torch.long:
            raise ValueError("expected int64 document IDs of shape [B,T]")
        if document_ids.device != logits.device or (document_ids < -1).any():
            raise ValueError("use local document IDs, -1 for padding")
        left, right = document_ids[:, :-1], document_ids[:, 1:]
        labels.masked_fill_((left != right) | (right < 0), ignore_index)
    return logits[:, :-1, :], labels
