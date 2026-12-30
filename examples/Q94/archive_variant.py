import torch
import torch.nn.functional as F


def archived_rule(
    logits: torch.Tensor,
    target_perplexity: float,
    max_length: int,
    learning_rate: float = 1.0,
    initial_mu: float | None = None,
    eos_token_id: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Counterexample only. This rule deliberately uses the wrong tail and units.
    Use solution.py for Mirostat 2.

    Args:
        logits: Model logits (batch, vocab_size)
        target_perplexity: Target perplexity τ to maintain
        max_length: Maximum sequence length
        learning_rate: Learning rate η for μ updates
        initial_mu: Initial μ value (default: 2 * target_perplexity)
        eos_token_id: End-of-sequence token ID

    Returns:
        sequences: Generated token sequences (batch, max_length)
        mu_history: History of μ values (batch, max_length)
    """
    batch_size, vocab_size = logits.shape
    device = logits.device

    import math
    if not all(math.isfinite(v) for v in (target_perplexity,learning_rate,
                                             0 if initial_mu is None else initial_mu)):
        raise ValueError("nonfinite parameter")
    if target_perplexity <= 0 or learning_rate < 0 or not vocab_size:
        raise ValueError("invalid target, learning rate or vocabulary")
    if (torch.isnan(logits).any() or torch.isposinf(logits).any()
            or not torch.isfinite(logits).any(dim=1).all()):
        raise ValueError("each row needs at least one finite candidate")
    # Historical exercise only. See solution.py for Mirostat 2.
    mu_target = 2.0 * target_perplexity

    # Initialize current mu estimate
    if initial_mu is None:
        mu = torch.full((batch_size,), mu_target, dtype=torch.float32, device=device)
    else:
        mu = torch.full((batch_size,), initial_mu, dtype=torch.float32, device=device)

    # Initialize outputs
    sequences = torch.full((batch_size, max_length), eos_token_id, dtype=torch.long, device=device)
    mu_history = torch.zeros(batch_size, max_length, dtype=torch.float32, device=device)

    # Track which sequences have finished
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    # Scores do not change across time in this exercise.
    scores = logits.to(torch.float64)
    surprise = -F.log_softmax(scores, dim=-1) / math.log(2.0)
    # Generate tokens
    for step in range(max_length):
        # Store current mu values BEFORE sampling and updating
        mu_history[:, step] = mu.clone()

        # For each batch element, select adaptive threshold
        selected_tokens = torch.zeros(batch_size, dtype=torch.long, device=device)

        for b in range(batch_size):
            if finished[b]:
                # If finished, continue with EOS
                selected_tokens[b] = eos_token_id
                continue

            # Sort finite candidates only. Normalize again on the selected
            # logits, so no underflowed global probability becomes a divisor.
            valid = torch.isfinite(scores[b]).nonzero(as_tuple=True)[0]
            values, order = surprise[b,valid].sort(descending=True)
            counts = torch.arange(1, values.numel()+1, device=device)
            means = values.cumsum(0) / counts
            k = max(1, int((means > mu[b]).sum().item()))
            top_k_indices = valid[order[:k]]
            top_k_probs = F.softmax(scores[b,top_k_indices], dim=0)

            # Sample from top-k
            local_idx = torch.multinomial(top_k_probs, num_samples=1).item()
            sampled_token = top_k_indices[local_idx].item()
            selected_tokens[b] = sampled_token

            # Compute observed surprise for sampled token
            observed_surprise = surprise[b, sampled_token].item()

            # Update mu using learning rule
            # mu_{t+1} = mu_t - eta * (s_obs - mu_target)
            mu[b] = mu[b] - learning_rate * (observed_surprise - mu_target)

            # Check if EOS generated
            if sampled_token == eos_token_id:
                finished[b] = True

        # Store selected tokens
        sequences[:, step] = selected_tokens

        # Early stopping if all sequences finished
        if finished.all():
            mu_history[:,step+1:] = mu[:,None]
            break

    return sequences, mu_history
