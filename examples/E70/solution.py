import math

import torch
import torch.nn.functional as F


def _residual(log_p, log_q):
    """Normalize the positive part of p - q without an absolute cutoff."""
    larger = log_p > log_q
    if larger.any():
        # p - q = p * (1 - exp(log q - log p)). expm1 retains small gaps.
        gap = log_q[larger] - log_p[larger]
        weights = torch.full_like(log_p, -math.inf)
        weights[larger] = log_p[larger] + (-torch.expm1(gap)).log()
    else:
        # If a vanishing tail loses mass, even double precision can round
        # both dominant probabilities to 1. Allocate that mass only among
        # tied finite entries, in proportion to their common probabilities.
        tied = torch.isfinite(log_p) & (log_p == log_q)
        if not tied.any():
            raise ArithmeticError("no representable residual distribution")
        weights = log_p.masked_fill(~tied, -math.inf)
    return F.softmax(weights, dim=-1)


def speculative_sampling(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    gamma: int = 5,
    temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Perform speculative sampling with draft model proposals and target verification.

    Args:
        draft_logits: Draft model logits for K+1 positions (batch, K+1, vocab_size)
        target_logits: Target model logits for K+1 positions (batch, K+1, vocab_size)
        draft_tokens: Tokens proposed by draft model (batch, K)
        gamma: Number of speculative tokens to verify (K)
        temperature: Sampling temperature for adjusted distribution

    Returns:
        accepted_tokens: Accepted token sequences (batch, max_accepted + 1)
        num_accepted: Accepted draft counts (batch,). Each row contains
            num_accepted[b] + 1 valid tokens followed by zero padding.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if type(gamma) is not int or gamma < 1:
        raise ValueError("gamma must be a positive integer")
    if (draft_logits.ndim != 3 or target_logits.shape != draft_logits.shape
            or draft_logits.size(1) != gamma + 1 or not draft_logits.numel()
            or draft_tokens.shape != (draft_logits.size(0), gamma)):
        raise ValueError("expected logits [B, K+1, V] and draft tokens [B, K]")
    batch_size, _, vocab_size = draft_logits.shape
    device = draft_logits.device
    if (draft_tokens.dtype not in (torch.int32, torch.int64)
            or ((draft_tokens < 0) | (draft_tokens >= vocab_size)).any()):
        raise ValueError("draft tokens must be integer vocabulary IDs")
    if target_logits.device != device:
        raise ValueError("both logit tensors must share a device")

    def log_probs(scores):
        # Center before temperature scaling to avoid overflowing large logits.
        z = scores.to(torch.float64)
        if (torch.isnan(z).any() or torch.isposinf(z).any()
                or not torch.isfinite(z).any(dim=-1).all()):
            raise ValueError("each score row needs a finite candidate")
        return F.log_softmax((z - z.amax(dim=-1, keepdim=True)) / temperature, dim=-1)

    # Only the target supplies the bonus distribution.
    log_q = log_probs(draft_logits[:, :gamma])
    log_p = log_probs(target_logits)

    # Track accepted tokens for each batch element
    # Maximum possible: gamma accepted + 1 bonus/resampled token
    max_tokens = gamma + 1
    accepted_tokens = torch.zeros(
        batch_size, max_tokens,
        dtype=torch.long,
        device=device
    )

    num_accepted = torch.zeros(batch_size, dtype=torch.long, device=device)

    # Process each batch element independently
    for b in range(batch_size):
        accepted_count = 0

        # Verify each draft token sequentially
        for i in range(gamma):
            # Get the proposed token
            token = draft_tokens[b, i].item()

            # Compare probabilities as a ratio even if both would round
            # to zero after exponentiation. A masked draft is impossible.
            log_draft = log_q[b, i, token].item()
            log_target = log_p[b, i, token].item()
            if not math.isfinite(log_draft):
                raise ValueError("proposed token has zero draft probability")
            acceptance_ratio = math.exp(min(0.0, log_target - log_draft))
            draw = torch.rand(1, dtype=torch.float64, device=device).item()
            if draw < acceptance_ratio:
                # Accept token
                accepted_tokens[b, accepted_count] = token
                accepted_count += 1
            else:
                # A rejection invalidates the rest of the proposed prefix.
                adjusted_probs = _residual(log_p[b, i], log_q[b, i])

                # Sample from adjusted distribution
                resampled_token = torch.multinomial(adjusted_probs, num_samples=1).item()
                accepted_tokens[b, accepted_count] = resampled_token

                # Don't increment accepted_count for resampled token
                # But we do add it to the sequence
                break

        # Store number of accepted tokens (not including resampled)
        num_accepted[b] = accepted_count

        # If all gamma tokens were accepted, sample one bonus token
        if accepted_count == gamma:
            # Sample from target distribution at position gamma
            bonus_token = torch.multinomial(
                log_p[b, gamma].exp(),
                num_samples=1
            ).item()
            accepted_tokens[b, accepted_count] = bonus_token

    # Trim accepted_tokens to actual maximum length
    max_len = (num_accepted.max() + 1).item()
    accepted_tokens = accepted_tokens[:, :max_len]

    return accepted_tokens, num_accepted
