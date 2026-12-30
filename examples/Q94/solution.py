"""Mirostat 2 (Basu et al., Appendix E, algorithm 2).

Here we keep the model logits fixed for the duration of a trace. To decode
a changing context, call mirostat_step again with fresh logits and the
updated threshold. Surprise is measured under the original model.
"""
import math
import torch


def _bits(logits):
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.size(-1):
        raise ValueError("expected floating logits of shape [batch, vocabulary]")
    if (logits.isnan() | logits.isposinf()).any() or not logits.isfinite().any(-1).all():
        raise ValueError("each row needs a finite option, no NaN or positive infinity")
    return -logits.double().log_softmax(-1) / math.log(2)


def _candidates(bits, threshold):
    keep = bits <= threshold[:, None]
    # Course convention for an empty set: keep one most probable token.
    # The threshold can drop below zero after a large update.
    best = bits.argmin(dim=-1, keepdim=True)
    return keep.scatter(1, best, True)


def mirostat_step(logits, threshold, tau, learning_rate=1., generator=None):
    """One sample per row. tau is a target in bits, not perplexity."""
    if not (math.isfinite(tau) and tau >= 0 and
            math.isfinite(learning_rate) and learning_rate >= 0):
        raise ValueError("invalid target or learning rate")
    bits = _bits(logits)
    mu = torch.as_tensor(threshold, device=bits.device, dtype=bits.dtype)
    if mu.ndim == 0:
        mu = mu.expand(bits.size(0))
    if mu.shape != (bits.size(0),) or not mu.isfinite().all():
        raise ValueError("one finite threshold per row")
    keep = _candidates(bits, mu)
    scores = logits.double().masked_fill(~keep, -torch.inf)
    ids = torch.multinomial(scores.softmax(-1), 1, generator=generator)
    observed = bits.gather(1, ids).squeeze(1)
    after = mu - learning_rate * (observed - tau)
    if not after.isfinite().all():
        raise FloatingPointError("threshold is outside the representable range")
    return ids.squeeze(1), after


def mirostat_sampling(logits, target_perplexity, max_length, learning_rate=1.,
                      initial_mu=None, eos_token_id=2, *, generator=None):
    """Return token IDs and thresholds before each draw. -1 disables EOS.

    target_perplexity is on a linear scale. For a target of 2 bits, pass 4.
    An EOS outside this toy vocabulary cannot be drawn and acts as disabled.
    """
    if not math.isfinite(target_perplexity) or target_perplexity < 1:
        raise ValueError("perplexity must be finite and >= 1")
    if type(max_length) is not int or max_length < 0:
        raise ValueError("length must be a nonnegative integer")
    if type(eos_token_id) is not int or eos_token_id < -1:
        raise ValueError("invalid EOS token")
    tau = math.log2(target_perplexity)
    start = 2 * tau if initial_mu is None else initial_mu
    if not math.isfinite(start) or not math.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("invalid sampling parameters")
    batch = _bits(logits).size(0)
    mu = torch.full((batch,), start, device=logits.device, dtype=torch.float64)
    shape = (batch, max_length)
    tokens = torch.full(shape, eos_token_id, device=logits.device, dtype=torch.long)
    history = mu.new_empty(shape)
    active = torch.ones_like(mu, dtype=torch.bool)
    for t in range(max_length):
        history[:, t] = mu
        if not active.any():
            history[:, t:] = mu[:, None]
            break
        chosen, new_mu = mirostat_step(logits[active], mu[active], tau,
                                       learning_rate, generator)
        tokens[active, t] = chosen
        mu[active] = new_mu
        active = active & (tokens[:, t] != eos_token_id)
    return tokens, history
