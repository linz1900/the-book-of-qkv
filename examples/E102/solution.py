"""
Solution for E102: Multimodal Token Budget Allocation
Dynamic token allocation across modalities based on importance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class MultimodalTokenBudgetAllocator(nn.Module):
    """Dynamically allocate tokens across modalities."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        total_budget: int,
        min_tokens_per_modality: int = 32
    ):
        super().__init__()
        if (type(total_budget) is not int or total_budget < 0
                or type(min_tokens_per_modality) is not int or min_tokens_per_modality < 0
                or any(type(d) is not int or d <= 0 for d in modality_dims.values())):
            raise ValueError("use nonnegative integer budgets and positive feature widths")
        self.total_budget = total_budget
        self.min_tokens = min_tokens_per_modality

        # Importance scoring networks per modality
        self.importance_scorers = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(dim, max(1, dim // 2)),
                nn.ReLU(),
                nn.Linear(max(1, dim // 2), 1)
            )
            for modality, dim in modality_dims.items()
        })

    def score_importance(
        self,
        features: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Compute importance score for each modality.

        Args:
            features: Dict of {modality: (B, N, d) features}

        Returns:
            scores: Dict of {modality: scalar score}
        """
        scores = {}
        for modality, feat in features.items():
            if (modality not in self.importance_scorers or feat.ndim != 3
                    or feat.shape[0] == 0 or not feat.is_floating_point()
                    or feat.size(-1) != self.importance_scorers[modality][0].in_features):
                raise ValueError("expected a known modality with a [B,N,d] tensor")
            if not feat.shape[1]:
                continue
            # One integer quota per modality is shared across this dense batch.
            global_feat = feat.mean(dim=(0, 1))  # (d,)

            # Score
            score = self.importance_scorers[modality](global_feat)
            scores[modality] = torch.sigmoid(score).item()

        return scores

    def allocate_budget(
        self,
        importance_scores: Dict[str, float],
        available_tokens: Dict[str, int]
    ) -> Dict[str, int]:
        """
        Allocate budget based on importance scores.

        Args:
            importance_scores: Per-modality importance
            available_tokens: Current token count per modality

        Returns:
            allocated_tokens: Target tokens per modality
        """
        from fractions import Fraction
        import math
        if any(type(n) is not int or n < 0 for n in available_tokens.values()):
            raise ValueError("capacities must be nonnegative integers")
        keys = [k for k in self.importance_scorers if available_tokens.get(k, 0)]
        if set(available_tokens) - set(self.importance_scorers):
            raise ValueError("unknown modality")
        scores = {}
        for k in keys:
            v = importance_scores.get(k)
            if v is None or not math.isfinite(v) or v < 0:
                raise ValueError("need finite nonnegative importance for each active modality")
            scores[k] = Fraction(float(v))

        # A short source keeps all of its tokens, never an invented duplicate.
        quota = {k:min(self.min_tokens, available_tokens[k]) for k in keys}
        left = min(self.total_budget, sum(available_tokens.values())) - sum(quota.values())
        if left < 0:
            raise ValueError("budget cannot cover all active modality minima")

        while left:
            active = [k for k in keys if quota[k] < available_tokens[k]]
            total = sum(scores[k] for k in active)
            shares = {k:(left * scores[k] / total if total else Fraction(left, len(active)))
                      for k in active}
            # Saturate capped sources and reallocate before rounding.
            full = [k for k in active if shares[k] >= available_tokens[k] - quota[k]]
            if full:
                for k in full:
                    left -= available_tokens[k] - quota[k]
                    quota[k] = available_tokens[k]
                continue
            for k in active:
                n = int(shares[k])
                quota[k] += n
                left -= n
            order = sorted(active, key=lambda k: shares[k] % 1, reverse=True)
            for k in order[:left]:
                quota[k] += 1
            break
        return quota

    def resample_features(
        self,
        features: torch.Tensor,
        target_tokens: int
    ) -> torch.Tensor:
        """
        Resample features to target number of tokens.

        Args:
            features: (B, N, d)
            target_tokens: Target N

        Returns:
            resampled: (B, target_tokens, d)
        """
        B, N, d = features.shape

        if type(target_tokens) is not int or not 0 <= target_tokens <= N:
            raise ValueError("target must not exceed available tokens")
        if target_tokens == 0:
            return features[:, :0]
        if N == target_tokens:
            return features

        # Use adaptive pooling
        features_transposed = features.transpose(1, 2)  # (B, d, N)
        resampled = F.adaptive_avg_pool1d(features_transposed, target_tokens)
        return resampled.transpose(1, 2)  # (B, target_tokens, d)

    def forward(
        self,
        features: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Allocate budget and resample features.

        Args:
            features: Dict of {modality: (B, N, d) features}

        Returns:
            resampled_features: Dict with budget-constrained features
        """
        if any(f.ndim != 3 for f in features.values()):
            raise ValueError("expected features of shape [B,N,d]")
        if len({f.size(0) for f in features.values()}) > 1:
            raise ValueError("all modalities need the same batch size")
        # Discrete quotas cannot backpropagate into the importance scorer.
        # Train it separately if the scoring networks are not already fitted.
        importance_scores = self.score_importance(features)

        # Get current token counts
        available_tokens = {m: f.shape[1] for m, f in features.items()}

        # Allocate budget
        target_tokens = self.allocate_budget(importance_scores, available_tokens)

        # Resample features
        resampled = {}
        for modality, feat in features.items():
            if target_tokens.get(modality, 0):
                resampled[modality] = self.resample_features(feat, target_tokens[modality])

        return resampled


    def forward_individual(self, features, valid=None):
        """Allocate independently for each example and return a list of dicts.

        Each output value has shape [1, slots_for_this_example, width].
        valid maps modality names to optional [B,N] Boolean masks.
        """
        if not features:
            return []
        valid = {} if valid is None else valid
        if set(valid) - set(features):
            raise ValueError("mask for a missing modality")
        if any(f.ndim != 3 for f in features.values()):
            raise ValueError("expected features of shape [B,N,d]")
        counts = {f.size(0) for f in features.values()}
        if len(counts) != 1:
            raise ValueError("inconsistent batch sizes")
        output = []
        for i in range(counts.pop()):
            row = {}
            for name, x in features.items():
                if name in valid:
                    m = valid[name]
                    if m.dtype != torch.bool or m.shape != x.shape[:2]:
                        raise ValueError("expected a Boolean mask per modality")
                    row[name] = x[i, m[i]][None]
                else:
                    row[name] = x[i:i+1]
            output.append(self.forward(row))
        return output


def allocate_multimodal_budget(
    features: Dict[str, torch.Tensor],
    modality_dims: Dict[str, int],
    total_budget: int,
    min_tokens: int = 32
) -> Dict[str, torch.Tensor]:
    """
    Functional interface for budget allocation.

    Args:
        features: Dict of modality features
        modality_dims: Dimension of each modality
        total_budget: Total token budget
        min_tokens: Minimum tokens per modality

    Returns:
        Resampled features within budget
    """
    allocator = MultimodalTokenBudgetAllocator(modality_dims, total_budget, min_tokens)
    if features:
        allocator = allocator.to(next(iter(features.values())))
    return allocator(features)
