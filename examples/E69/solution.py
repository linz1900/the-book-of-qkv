import torch
import torch.nn.functional as F


def token_healing(
    prompt_tokens: torch.Tensor,
    logits: torch.Tensor,
    tokenizer_vocab: dict[int, str],
    max_new_tokens: int,
    temperature: float = 1.0,
    *, fallback_token_id: int | None = None
) -> torch.Tensor:
    """
    Generate text with token healing at prompt boundary.

    Args:
        prompt_tokens: Input prompt tokens (batch, prompt_len)
        logits: Logits for next token after healing context (batch, vocab_size)
        tokenizer_vocab: Mapping from token ID to decoded string
        max_new_tokens: Number of new tokens to generate
        temperature: Positive sampling temperature
        fallback_token_id: Optional explicit padding when no continuation exists.
            By default stop and repeat the last prompt token as a marker, with a warning.
            Pass a dedicated pad ID to keep this marker distinct from generated text.

    Returns:
        output_tokens: Full sequence including healed prompt (batch, prompt_len + max_new_tokens)
    """
    if (prompt_tokens.ndim != 2 or logits.ndim != 2
            or prompt_tokens.dtype not in (torch.int32, torch.int64)
            or not logits.is_floating_point() or prompt_tokens.device != logits.device):
        raise ValueError("expected integer [B,P] prompts and floating [B,V] logits on one device")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("expected a nonnegative integer token budget")
    batch_size, prompt_len = prompt_tokens.shape
    vocab_size = logits.shape[1]
    device = prompt_tokens.device

    import warnings, math
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if logits.size(0) != batch_size or not vocab_size:
        raise ValueError("bad shape or output length")
    if torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("NaN and positive infinity are invalid scores")
    if fallback_token_id is not None and (type(fallback_token_id) is not int
                                          or not 0 <= fallback_token_id < vocab_size):
        raise ValueError("provide a padding ID in the vocabulary")
    if prompt_len < 2:
        raise AssertionError("Need at least 2 tokens to perform healing")

    # Initialize output with prompt tokens
    output_tokens = torch.zeros(
        batch_size, prompt_len + max_new_tokens,
        dtype=torch.long,
        device=device
    )
    output_tokens[:, :prompt_len] = prompt_tokens

    # Process each batch element independently
    for b in range(batch_size):
        # Get final token from prompt
        final_token_id = prompt_tokens[b, -1].item()

        # Get decoded text for final token
        if final_token_id not in tokenizer_vocab:
            # If token not in vocab, skip healing and keep original
            final_token_text = ""
            valid_token_ids = []
        else:
            final_token_text = tokenizer_vocab[final_token_id]

            # Find all tokens that start with this prefix
            valid_token_ids = []
            for token_id, token_text in tokenizer_vocab.items():
                if final_token_text and token_text.startswith(final_token_text):
                    valid_token_ids.append(token_id)

        # If valid healing tokens found, perform healing
        if len(valid_token_ids) > 0:
            # Create mask for valid tokens
            mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
            for token_id in valid_token_ids:
                if 0 <= token_id < vocab_size:
                    mask[token_id] = True

            # Apply temperature
            scaled_logits = logits[b].double()

            # Mask invalid tokens
            masked_logits = scaled_logits.masked_fill(~mask, float('-inf'))

            # Check if any valid logits remain (not all -inf)
            if not torch.isinf(masked_logits).all():
                # Compute probabilities
                probs = F.softmax((masked_logits - masked_logits.max()) / temperature, dim=-1)

                # Sample healed token
                healed_token = torch.multinomial(probs, num_samples=1).item()

                # Replace final prompt token with healed token
                output_tokens[b, prompt_len - 1] = healed_token
            # else: keep original token (all valid tokens had -inf logits)

        # Healing may fail even when other tokens are available. A completely
        # blocked row, however, has no probability distribution to sample.
        if max_new_tokens and not torch.isfinite(logits[b]).any():
            pad = final_token_id if fallback_token_id is None else fallback_token_id
            if not 0 <= pad < vocab_size:
                raise ValueError("no continuation and no valid padding ID")
            warnings.warn(f"row {b}: generation stopped, suffix padded with {pad}",
                          RuntimeWarning, stacklevel=2)
            output_tokens[b, prompt_len:] = pad
            continue
        # Generate remaining tokens
        # In this simplified version, we continue with the same logits
        for i in range(max_new_tokens):
            position = prompt_len + i

            # Apply temperature
            scaled_logits = (logits[b].double() - logits[b].max()) / temperature

            # Sample next token
            probs = F.softmax(scaled_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            output_tokens[b, position] = next_token

    return output_tokens
