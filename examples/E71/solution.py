import torch
import torch.nn.functional as F


def classifier_free_guidance_sampling(
    conditional_logits: torch.Tensor,
    unconditional_logits: torch.Tensor,
    guidance_scale: float,
    max_length: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int = 2
) -> torch.Tensor:
    """
    Generate sequences using classifier-free guidance sampling.

    Args:
        conditional_logits: Logits from conditional model (batch, vocab_size)
        unconditional_logits: Logits from unconditional model (batch, vocab_size)
        guidance_scale: Guidance weight w
        max_length: Maximum sequence length to generate
        temperature: Sampling temperature
        top_k: Keep only top-k tokens
        top_p: Nucleus sampling threshold
        eos_token_id: End-of-sequence token ID

    Returns:
        sequences: Generated token sequences (batch, max_length)
    """
    if (conditional_logits.ndim != 2 or unconditional_logits.ndim != 2
            or not conditional_logits.is_floating_point()
            or not unconditional_logits.is_floating_point()
            or conditional_logits.device != unconditional_logits.device):
        raise ValueError("expected floating logits [B,V] on a common device")
    batch_size, vocab_size = conditional_logits.shape
    device = conditional_logits.device

    import math
    if conditional_logits.shape != unconditional_logits.shape or vocab_size == 0:
        raise ValueError("the two nonempty vocabularies must have the same shape")
    if type(max_length) is not int or max_length < 0:
        raise ValueError("expected a nonnegative integer length")
    if type(eos_token_id) is not int or not 0 <= eos_token_id < vocab_size:
        raise ValueError("EOS must be a vocabulary ID")
    if temperature <= 0 or not math.isfinite(temperature) or not math.isfinite(guidance_scale):
        raise ValueError("temperature must be positive and guidance finite")
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be a positive integer")
    if top_p is not None and (isinstance(top_p, bool) or not 0 < top_p <= 1):
        raise ValueError("top_p must be in (0, 1]")
    # A fixed-width result must already contain EOS when the loop exits early.
    sequences = torch.full((batch_size, max_length), eos_token_id, dtype=torch.long, device=device)

    # Track which sequences have finished (generated EOS)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    # These scores are fixed for the whole exercise. Check before any draw.
    if not (torch.isfinite(conditional_logits).all() and torch.isfinite(unconditional_logits).all()):
        raise ValueError("guidance requires finite logits")
    # At the endpoints a subtract/add round trip can erase the selected logits.
    if guidance_scale == 0:
        guided = unconditional_logits
    elif guidance_scale == 1:
        guided = conditional_logits
    else:
        # A separate constant shift of either row cancels in the final softmax.
        c = conditional_logits - conditional_logits.amax(-1, keepdim=True)
        u = unconditional_logits - unconditional_logits.amax(-1, keepdim=True)
        guided = u + guidance_scale * (c - u)
    if not torch.isfinite(guided).all():
        raise ValueError("guidance requires finite logits")
    for step in range(max_length):
        guided_logits = guided
        # Center before scaling so the maximum cannot overflow on division.
        guided_logits = guided_logits - guided_logits.amax(dim=-1, keepdim=True)
        # Apply temperature scaling
        if temperature != 1.0:
            guided_logits = guided_logits / temperature

        # Apply top-k filtering if specified
        if top_k is not None:
            # Get top-k values and indices
            top_k_values, top_k_indices = guided_logits.topk(min(top_k, vocab_size), dim=-1)

            # Create mask for tokens not in top-k
            mask = torch.ones_like(guided_logits, dtype=torch.bool)
            mask.scatter_(1, top_k_indices, False)

            # Set non-top-k tokens to -inf
            guided_logits = guided_logits.masked_fill(mask, float('-inf'))

        # Apply top-p (nucleus) filtering if specified
        if top_p is not None:
            # Sort logits in descending order
            sorted_logits, sorted_indices = torch.sort(guided_logits, descending=True, dim=-1)

            # Compute cumulative probabilities
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # Remove tokens with cumulative probability above threshold
            # Keep first token that exceeds threshold
            sorted_indices_to_remove = cumulative_probs > top_p

            # Shift right to keep first token above threshold
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = False

            # Scatter back to original indexing
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )

            guided_logits = guided_logits.masked_fill(indices_to_remove, float('-inf'))

        # Convert to probabilities
        probs = F.softmax(guided_logits, dim=-1)

        # Sample next token
        # For finished sequences, force EOS token
        next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

        # For finished sequences, use EOS
        next_token = torch.where(finished, eos_token_id, next_token)

        # Store token
        sequences[:, step] = next_token

        # Update finished status
        finished = finished | (next_token == eos_token_id)

        # If all sequences finished, can break early
        if finished.all():
            break

    return sequences
