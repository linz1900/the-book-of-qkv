"""Diverse beam search on fixed per-row logits.
Adapted from JonnesLin/mle-leetcode Q90, © 2026 MLE-Leetcode Contributors,
CC BY-SA 4.0. Group penalties affect search, not reported log probabilities.
"""
import math
import torch


def diverse_beam_search(
    logits: torch.Tensor,
    num_beams: int,
    num_groups: int,
    diversity_penalty: float,
    max_length: int,
    length_penalty: float = 1.0,
    eos_token_id: int = 2,
    pad_token_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [batch, beams, length] tokens and [batch, beams] scores.

    A zero diversity penalty runs a single unconstrained beam group.
    Each group otherwise retains its own quota. EOS contributes one token
    and one log probability. Forced padding after EOS contributes neither.
    """
    limits = (num_beams, num_groups, max_length, eos_token_id, pad_token_id)
    if any(type(x) is not int for x in limits):
        raise TypeError("integer beam counts, length and token IDs required")
    if min(num_beams, num_groups, max_length) < 1 or num_beams % num_groups:
        raise ValueError("positive length and equally sized beam groups required")
    if any(not math.isfinite(x) or x < 0 for x in (diversity_penalty, length_penalty)):
        raise ValueError("penalties must be finite and nonnegative")
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.shape[0]:
        raise ValueError("expected floating-point logits [batch, vocab]")
    batch, vocab = logits.shape
    if not (0 <= eos_token_id < vocab and 0 <= pad_token_id < vocab):
        raise ValueError("token ID outside vocabulary")
    if torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("invalid logits")

    groups = 1 if diversity_penalty == 0 else num_groups
    width = num_beams // groups
    device = logits.device
    output_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    dtype = torch.float64
    # A distinct PAD symbol is reserved for finished beams. Normalize over
    # the supplied model vocabulary before excluding it from live expansions.
    allowed = torch.isfinite(logits)
    if pad_token_id != eos_token_id:
        allowed[:, pad_token_id] = False
    if (allowed.sum(dim=-1) < width).any():
        raise ValueError("too few distinct legal first tokens for this beam width")
    model_logp = logits.to(dtype).log_softmax(dim=-1).masked_fill(~allowed, -torch.inf)

    # A group begins with ONE empty sequence, not width identical parents.
    shape = (batch, groups, width)
    seq = torch.full((*shape, max_length), pad_token_id, dtype=torch.long, device=device)
    length = torch.zeros(shape, dtype=torch.long, device=device)
    done = torch.zeros(shape, dtype=torch.bool, device=device)
    rank = torch.full(shape, -torch.inf, dtype=dtype, device=device)
    rank[:, :, 0] = 0
    raw = rank.clone()

    for step in range(max_length):
        selected = torch.zeros_like(allowed)
        for g in range(groups):
            # Apply a single penalty per token, even if several groups chose it.
            adjusted = model_logp - diversity_penalty * selected.to(dtype)
            candidate = rank[:, g, :, None] + adjusted[:, None, :]
            frozen = done[:, g]
            candidate = candidate.masked_fill(frozen.unsqueeze(-1), -torch.inf)
            candidate[:, :, pad_token_id] = torch.where(
                frozen, rank[:, g], candidate[:, :, pad_token_id]
            )

            # Stable order breaks ties by parent index and then by token ID.
            flat = candidate.flatten(1)
            indices = flat.argsort(dim=-1, descending=True, stable=True)[:, :width]
            if not flat.gather(1,indices).isfinite().all():
                raise ValueError("candidate score overflow")
            parent = indices // vocab
            token = indices % vocab
            inherited = frozen.gather(1, parent)
            # Gather all parents before mutating any of their storage.
            if step:
                prefix = seq[:, g, :, :step].gather(
                    1, parent[:, :, None].expand(-1, -1, step)
                )
                seq[:, g, :, :step] = prefix
            seq[:, g, :, step] = token
            rank[:, g] = flat.gather(1, indices)
            increment = model_logp.gather(1, token).masked_fill(inherited, 0.)
            raw[:, g] = raw[:, g].gather(1, parent) + increment
            length[:, g] = length[:, g].gather(1, parent) + (~inherited).long()
            done[:, g] = inherited | (token == eos_token_id)
            # Ignore forced padding. A live EOS still counts in the current step.
            chosen = torch.zeros_like(logits, dtype=torch.long)
            chosen.scatter_add_(1, token, (~inherited).long())
            selected |= chosen > 0
        if done.all():
            break

    denom = length.to(dtype).pow(length_penalty)
    if not denom.isfinite().all():
        raise ValueError("length normalization overflow")
    scores = raw / denom
    if scores.to(output_dtype).isfinite().all():
        scores = scores.to(output_dtype)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    seq = seq.gather(2, order.unsqueeze(-1).expand_as(seq))
    return seq.flatten(1, 2), scores.gather(2, order).flatten(1)

