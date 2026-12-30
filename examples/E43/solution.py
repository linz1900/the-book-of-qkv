"""
RoPE Interpolation vs Extrapolation Comparison

Key insight: Compare different scaling methods for context extension.
"""

import torch
import math
from typing import Tuple


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_with_scaling(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    scaling_method: str,
    target_length: int,
    training_length: int,
    head_dim: int | None = None,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE with context length scaling.

    Args:
        q, k: Query and key tensors
        position_ids: Position indices
        scaling_method: 'linear', 'ntk', 'yarn', 'dynamic'
        target_length: Target context length
        training_length: Original training length
        head_dim: Head dimension
        theta: Base frequency

    Returns:
        (q_rot, k_rot)
    """
    device = q.device
    dtype = q.dtype

    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("Expected compatible [batch, heads, length, width] tensors")
    if head_dim is None:
        head_dim = q.shape[-1]
    if not q.is_floating_point() or q.dtype != k.dtype or k.device != device:
        raise ValueError("Expected a common floating dtype and device")
    if head_dim != q.shape[-1] or head_dim <= 0 or head_dim % 2:
        raise ValueError("Invalid head width")
    if (type(training_length) is not int or type(target_length) is not int
            or min(training_length, target_length) <= 0 or not math.isfinite(theta) or theta <= 0):
        raise ValueError("Lengths and theta must be positive")
    if position_ids.shape != (q.shape[0], q.shape[2]) or position_ids.dtype not in (torch.long, torch.int32):
        raise ValueError("Expected integer position_ids of shape [batch, length]")
    if (position_ids < 0).any():
        raise ValueError("Negative positions are not supported")
    pos = position_ids.to(device=device, dtype=torch.float64)
    ratio = target_length / training_length
    power = torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim
    inv_freq = theta ** (-power)
    magnitude = 1.0
    if scaling_method == "linear":
        inv_freq = inv_freq / ratio
    elif scaling_method == "ntk":
        if head_dim <= 2:
            raise ValueError("NTK base scaling requires head_dim > 2")
        base = theta * ratio ** (head_dim / (head_dim - 2))
        if not math.isfinite(base) or base <= 0:
            raise ValueError("invalid derived NTK base")
        inv_freq = base ** (-power)
    elif scaling_method == "yarn":
        # YaRN with full rotary width, 32/1 rotations and default temperature.
        if ratio < 1 or theta <= 1:
            raise ValueError("YaRN extension requires ratio >= 1 and theta > 1")
        def pair_at(turns):
            return math.log(training_length / (math.tau * turns), theta) * head_dim / 2
        lo = max(0, math.floor(pair_at(32)))
        hi = max(lo, min(head_dim - 1, math.ceil(pair_at(1))))
        pair = torch.arange(head_dim // 2, dtype=torch.float64, device=device)
        ramp = ((pair - lo) / max(.001, hi - lo)).clamp(0, 1)
        inv_freq = torch.lerp(inv_freq, inv_freq / ratio, ramp)
        magnitude = 1.0 + .1 * math.log(ratio)
    elif scaling_method == "sqrt":
        # Previous scalar approximation retained for comparison only.
        inv_freq = inv_freq / math.sqrt(ratio)
    elif scaling_method == "dynamic":
        # Use each request's observed length; batch neighbors cannot change its result.
        if pos.numel():
            used = pos.amax(1, keepdim=True) + 1
            pos = pos / (used / training_length).clamp_min(1.0)
    elif scaling_method != "none":
        raise ValueError(f"Unknown scaling method: {scaling_method}")
    angles = pos.unsqueeze(-1) * inv_freq
    if not torch.isfinite(inv_freq).all() or not torch.isfinite(angles).all():
        raise ValueError("nonfinite scaled phase")
    cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    cos = torch.cat([cos, cos], dim=-1).to(dtype)
    sin = torch.cat([sin, sin], dim=-1).to(dtype)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)

    return magnitude * q_rot, magnitude * k_rot


def compare_contexts(steps=45, repeats=5, *, fixed_target=None):
    """Score one suffix with two contexts. Set fixed_target=16 to keep extension on."""
    import time
    import statistics
    from torch import nn
    from torch.nn import functional as F
    if steps <= 0 or repeats <= 0:
        raise ValueError("positive steps and repeats required")
    if fixed_target is not None and (type(fixed_target) is not int or fixed_target < 8):
        raise ValueError("the common target must cover the training length")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8200)
        # Four-letter alphabet. Distinct training and diagnostic strings.
        train = torch.tensor([[ord(c)-97 for c in word]
                              for word in ("abcdaabcd", "badcbadcb", "dcdabcdad", "bcadabcad")])
        test = torch.tensor([[ord(c)-97 for c in "cabdacbdabcdabcad"]])
        embed, proj, head = nn.Embedding(4, 16), nn.Linear(16, 48), nn.Linear(16, 4)
        optim = torch.optim.AdamW(nn.ModuleList([embed, proj, head]).parameters(), lr=.015)

        def predict(ids, mode, target):
            q, k, v = [t.unsqueeze(1) for t in proj(embed(ids)).chunk(3, -1)]
            pos = torch.arange(ids.size(1)).expand_as(ids)
            q, k = apply_rope_with_scaling(q, k, pos, mode, target, 8, 16)
            hidden = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return head(hidden.squeeze(1))

        for _ in range(steps):
            optim.zero_grad(set_to_none=True)
            logits = predict(train[:, :-1], "none", 8)
            loss = F.cross_entropy(logits.flatten(0, 1), train[:, 1:].flatten())
            loss.backward()
            optim.step()

        # Short input positions 8..15 and full positions 0..15 both predict
        # original tokens 9..16. No test target participates in training.
        targets = test[0, 9:]
        result = []
        with torch.inference_mode():
            for length in (8, 16):
                ids = test[:, 16 - length:16]
                target = length if fixed_target is None else fixed_target
                for mode in ("none", "linear", "ntk", "yarn", "dynamic"):
                    predict(ids, mode, target)
                    timings = []
                    for _ in range(repeats):
                        t0 = time.perf_counter_ns()
                        z = predict(ids, mode, target)
                        timings.append((time.perf_counter_ns() - t0) / 1e6)
                    nll = F.cross_entropy(z[0, -8:], targets, reduction="sum").item()
                    ppl = math.exp(nll / targets.numel())
                    if mode == "none":
                        base_ppl = ppl
                    result.append(dict(method=mode, length=length, target=target, tokens=targets.numel(),
                                       nll=nll, ppl=ppl, delta_vs_none=ppl-base_ppl,
                                       median_ms=statistics.median(timings)))
        return result


if __name__ == "__main__":
    print("=== RoPE Scaling Methods Comparison ===\n")

    batch, num_heads, seq_len, head_dim = 2, 4, 16, 64
    training_length = 2048
    target_length = 8192

    q = torch.randn(batch, num_heads, seq_len, head_dim)
    k = torch.randn(batch, num_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)

    for method in ["linear", "ntk", "yarn", "dynamic"]:
        q_rot, k_rot = apply_rope_with_scaling(
            q, k, position_ids, method, target_length, training_length, head_dim
        )
        print(f"{method:8s}: output shape {q_rot.shape}")

    print("\n=== Example finished ===")
