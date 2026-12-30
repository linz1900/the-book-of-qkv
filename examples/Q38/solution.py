import math
import torch
import torch.nn.functional as F
from typing import Optional, Tuple

class TemperatureSampler:
    def __init__(
        self,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None
    ):
        if top_k is not None and (type(top_k) != int or top_k <= 0):
            raise ValueError("top_k must be a positive integer")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0,1]")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive")

        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        self.seed = seed
        self.generators = {}
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)
        else:
            self.generator = None

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        probs = self.get_probabilities(logits)

        generator = self.generator
        if self.seed is not None and logits.device.type != "cpu":
            if logits.device not in self.generators:
                self.generators[logits.device] = torch.Generator(device=logits.device).manual_seed(self.seed)
            generator = self.generators[logits.device]
        # Sample
        next_tokens = torch.multinomial(
            probs,
            num_samples=1,
            generator=generator
        ).squeeze(-1)

        return next_tokens

    def _apply_temperature(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or not logits.is_floating_point() or logits.shape[-1] == 0:
            raise ValueError("floating logits of shape [batch,vocabulary] required")
        if torch.isnan(logits).any() or torch.isposinf(logits).any() or not torch.isfinite(logits).any(dim=1).all():
            raise ValueError("need one finite score per row and no NaN or positive infinity")
        # A scalar below the input format's range otherwise turns 0/T into 0/0.
        work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        limits = torch.finfo(work.dtype)
        if self.temperature < limits.tiny or self.temperature > limits.max:
            work = work.double()
        # Center first to keep the small difference between nearby large logits.
        peak = work.amax(-1, keepdim=True)
        delta = work - peak
        scaled = delta / self.temperature
        if self.temperature > 1:
            # Opposite finite extremes can overflow during subtraction.
            overflow = torch.isfinite(work) & torch.isneginf(delta)
            fallback = work / self.temperature - peak / self.temperature
            return torch.where(overflow, fallback, scaled)
        return scaled

    def _apply_top_k(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        batch_size, vocab_size = logits.shape

        # Clamp k to vocab_size
        k = min(k, vocab_size)

        # Get top-k values and indices
        top_k_indices = logits.argsort(dim=-1, descending=True, stable=True)[..., :k]
        top_k_values = logits.gather(-1, top_k_indices)

        # Create mask: set everything to -inf, then restore top-k
        filtered_logits = torch.full_like(logits, float('-inf'))
        filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_values)

        return filtered_logits

    def _apply_top_p(self, logits: torch.Tensor, p: float, original=None) -> torch.Tensor:
        if p == 1.0:
            return logits
        # Compare prefix mass before normalization. Equal logits have unit mass.
        weights = (logits.double() - logits.double().amax(-1, keepdim=True)).exp()
        rank = logits if original is None else original
        sorted_indices = rank.argsort(dim=-1, descending=True, stable=True)
        mass = weights.gather(-1, sorted_indices).cumsum(dim=-1)
        sorted_indices_to_remove = mass >= p * mass[..., -1:]

        # Shift right: always keep at least the first token
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        # Create mask in original (unsorted) order
        # Scatter the removal mask back to original indices
        indices_to_remove = torch.zeros_like(weights, dtype=torch.bool)
        indices_to_remove.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove
        )

        # Set filtered logits to -inf
        filtered_logits = logits.clone()
        filtered_logits[indices_to_remove] = float('-inf')

        return filtered_logits

    def get_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        # Filter by the original rank. Even a positive rescaling can
        # erase strict order in a finite representation.
        raw = logits
        logits = self._apply_temperature(raw)
        if self.top_k is not None:
            keep = self._apply_top_k(raw, self.top_k)
            logits = logits.masked_fill(torch.isneginf(keep), -torch.inf)

        # Apply top-p filtering
        if self.top_p is not None:
            logits = self._apply_top_p(logits, self.top_p, raw)

        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)

        return probs.to(raw.dtype)
