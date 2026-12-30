"""Incremental text generation with exact beam-prefix and stop handling."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Callable, Iterator, List, Optional, Union
import warnings
import math

import torch


@dataclass
class GenerationConfig:
    """Generation configuration - single source of truth"""
    # Decoding strategy
    strategy: str = "greedy"  # greedy, beam, top_k, top_p

    # Strategy-specific parameters
    num_beams: int = 1
    top_k: int = 50
    top_p: float = 0.9
    temperature: float = 1.0

    # Control parameters
    repetition_penalty: float = 1.0
    max_length: int = 512
    min_length: int = 0

    # Stop conditions
    stop_sequences: List[str] = field(default_factory=list)
    eos_token_id: int = 2
    pad_token_id: int = 0

    # Streaming
    stream: bool = True
    batch_size: int = 1
    callback: Optional[Callable[[int, int], None]] = None  # (row, token)

    def validate(self):
        """Fail fast on invalid config - no silent fallbacks"""
        if self.strategy not in ["greedy", "beam", "top_k", "top_p"]:
            raise ValueError(f"Invalid strategy: {self.strategy}")
        if self.callback is not None and not callable(self.callback):
            raise ValueError("callback must be callable")
        for field_name in ("num_beams", "top_k", "max_length", "min_length", "batch_size",
                           "eos_token_id", "pad_token_id"):
            if type(getattr(self, field_name)) is not int:
                raise ValueError(f"{field_name} must be an integer")
        if self.batch_size < 1 or self.eos_token_id < 0 or self.pad_token_id < 0:
            raise ValueError("positive batch size and nonnegative special IDs required")
        for field_name in ("temperature", "repetition_penalty", "top_p"):
            value = getattr(self, field_name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
        if self.num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {self.num_beams}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not 0 <= self.top_p <= 1:
            raise ValueError(f"top_p must be in [0, 1], got {self.top_p}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {self.max_length}")
        if self.min_length < 0:
            raise ValueError(f"min_length must be >= 0, got {self.min_length}")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")


@dataclass
class BeamHypothesis:
    """Beam search hypothesis - tracks one sequence path"""
    tokens: List[int]
    score: float  # Log probability sum
    is_finished: bool = False
    committed: int = 0  # Earlier tokens already delivered and removed from tokens.

    def __lt__(self, other):
        """Comparison for heap operations - higher score is better"""
        return self.score < other.score

    @property
    def length_normalized_score(self) -> float:
        """Length normalization to avoid short sequence bias"""
        length = self.committed + len(self.tokens)
        if length == 0:
            return float('-inf')
        # Length penalty formula from Wu et al. 2016
        return self.normalized(self.score, length)

    @staticmethod
    def normalized(score: float, length: int) -> float:
        return score / (((5 + length) / 6) ** 0.6)


class LogitsProcessor:
    """
    Logits manipulation - pure functions, no state
    Each method transforms logits in place for efficiency
    """

    @staticmethod
    def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Scale logits by temperature - controls randomness"""
        if temperature == 1.0:
            return logits
        return logits / temperature

    @staticmethod
    def apply_repetition_penalty(
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        penalty: float
    ) -> torch.Tensor:
        """
        Penalize tokens that appeared in input
        penalty > 1: discourage repetition
        penalty < 1: encourage repetition
        """
        if penalty == 1.0:
            return logits

        # Get unique tokens that appeared
        unique_tokens = torch.unique(input_ids)

        # Apply penalty: divide logits by penalty for repeated tokens
        # This reduces probability for tokens that appeared before
        for token_id in unique_tokens:
            if logits[token_id] > 0:
                logits[token_id] /= penalty
            else:
                logits[token_id] *= penalty

        return logits

    @staticmethod
    def apply_min_length_penalty(
        logits: torch.Tensor,
        current_length: int,
        min_length: int,
        eos_token_id: int
    ) -> torch.Tensor:
        """Prevent EOS before min_length - simple masking"""
        if current_length < min_length:
            logits[eos_token_id] = float('-inf')
        return logits

    @staticmethod
    def top_k_filtering(logits: torch.Tensor, top_k: int) -> torch.Tensor:
        """
        Filter to top-k tokens
        Set all other logits to -inf so they have zero probability
        """
        if top_k <= 0:
            return logits

        # Get top-k indices
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = float('-inf')
        return logits

    @staticmethod
    def top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """
        Nucleus sampling: keep smallest set with cumulative prob >= top_p
        Adapts to distribution sharpness
        """
        if top_p >= 1.0:
            return logits

        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)

        # Compute cumulative probabilities
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs >= top_p

        # Shift right to keep first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # Map back to original indices
        remove = torch.zeros_like(sorted_indices_to_remove).scatter_(-1, sorted_indices, sorted_indices_to_remove)
        logits.masked_fill_(remove, -torch.inf)

        return logits


class StopSequenceChecker:
    """
    Monitor generated tokens for stop sequences
    Efficient multi-pattern matching without buffering entire sequence
    """

    def __init__(self, stop_sequences: List[List[int]]):
        """
        Args:
            stop_sequences: List of token ID sequences to stop on
        """
        self.stop_sequences = stop_sequences
        self.max_len = max(len(seq) for seq in stop_sequences) if stop_sequences else 0
        # Rolling buffer for checking
        self.buffer = []

    def update(self, token_id: int) -> bool:
        """
        Add token and check if any stop sequence matched
        Returns: True if should stop
        """
        if not self.stop_sequences:
            return False

        self.buffer.append(token_id)

        # Keep only relevant history
        if len(self.buffer) > self.max_len:
            self.buffer.pop(0)

        # Check all stop sequences
        for stop_seq in self.stop_sequences:
            seq_len = len(stop_seq)
            if len(self.buffer) >= seq_len:
                if self.buffer[-seq_len:] == stop_seq:
                    return True

        return False

    def reset(self):
        """Reset buffer for new sequence"""
        self.buffer = []


@dataclass
class _Row:
    """An input row has one model history per live path, plus undecided suffixes."""
    ids: torch.Tensor
    beams: List[BeamHypothesis] = field(default_factory=lambda: [BeamHypothesis([], 0.)])
    finished: Optional[List[int]] = None
    finished_score: float = -float("inf")

    def commit(self, stops: List[List[int]]) -> List[int]:
        """Commit only tokens guaranteed to occur in the final visible result."""
        if not self.beams:
            if self.finished is None:
                raise ValueError("no finite next token")
            result, self.finished = self.finished, None
            return result

        # A prefix of a stop string might still disappear on a later step.
        # Even when all paths agree, never release such a suffix.
        paths = [beam.tokens for beam in self.beams]
        if self.finished is not None:
            paths.append(self.finished)
        limit = min(map(len, paths))
        for beam in self.beams:
            for stop in stops:
                for size in range(min(len(beam.tokens), len(stop) - 1), 0, -1):
                    if beam.tokens[-size:] == stop[:size]:
                        limit = min(limit, len(beam.tokens) - size)
                        break

        count = 0
        while count < limit and all(path[count] == paths[0][count] for path in paths[1:]):
            count += 1
        result = paths[0][:count]
        if count:
            for path in paths:
                del path[:count]
            for beam in self.beams:
                beam.committed += count
        return result


class AdvancedGenerator:
    """Decode lazily. All mutable search state belongs to one request."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.logits_processor = LogitsProcessor()

    def generate(
        self,
        input_ids: Union[torch.Tensor, List[int]],
        config: Optional[GenerationConfig] = None,
        **kwargs
    ) -> Union[Iterator[int], List[int]]:
        """Decode one prompt. The beam result is the best normalized path."""
        result = self.generate_batch([input_ids], config, **kwargs)
        if isinstance(result, list):
            return result[0]
        return (tokens[0] for tokens in result)

    def generate_batch(
        self,
        batch_input_ids: List[Union[torch.Tensor, List[int]]],
        config: Optional[GenerationConfig] = None,
        **kwargs
    ) -> Union[Iterator[List[Optional[int]]], List[List[int]]]:
        """Stream columns in input order or collect one list per prompt.

        None means a row is waiting for a safe prefix or has finished. The
        callback receives (row_index, token_id) only for visible output.
        Compatible histories share one model call per step, without padding.
        """
        cfg = GenerationConfig(**kwargs) if config is None else replace(config, **kwargs)
        cfg.validate()
        stops = [list(self.tokenizer.encode(text, add_special_tokens=False))
                 for text in cfg.stop_sequences]
        stops = sorted(filter(bool, stops), key=len, reverse=True)
        rows = []
        for ids in batch_input_ids:
            if isinstance(ids, list):
                ids = torch.tensor(ids, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) == 0:
                raise ValueError("provide one nonempty prompt per row")
            rows.append(_Row(ids.clone()))

        columns = self._stream(rows, cfg, stops)
        if cfg.stream:
            return columns
        output = [[] for _ in rows]
        for column in columns:
            for i, token in enumerate(column):
                if token is not None:
                    output[i].append(token)
        return output

    def _stream(self, rows: List[_Row], cfg: GenerationConfig,
                stops: List[List[int]]) -> Iterator[List[Optional[int]]]:
        """Advance each active row once before asking for another model step."""
        for step in range(cfg.max_length):
            groups = defaultdict(list)
            for i, row in enumerate(rows):
                if row.beams:
                    groups[row.ids.device, row.ids.dtype, row.ids.size(1)].append(i)
            if not groups:
                break

            ready = [[] for _ in rows]
            for indices in groups.values():
                self._step_group(rows, indices, ready, cfg, stops, step)
            for column in zip_longest(*ready):
                if cfg.callback is not None:
                    for i, token in enumerate(column):
                        if token is not None:
                            cfg.callback(i, token)
                yield list(column)

    @torch.no_grad()
    def _step_group(self, rows: List[_Row], indices: List[int], ready: List[List[int]],
                    cfg: GenerationConfig, stops: List[List[int]], step: int) -> None:
        """Combine all live beams of equal input length into one forward pass."""
        inputs = torch.cat([rows[i].ids for i in indices], dim=0)
        logits = self.model(inputs).logits[:, -1, :]
        if logits.size(0) != inputs.size(0):
            raise ValueError("expected one logit vector per model input")
        offset = 0
        for i in indices:
            row = rows[i]
            end = offset + len(row.beams)
            self._advance(row, logits[offset:end], cfg, stops, step)
            ready[i] = row.commit(stops)
            offset = end

    def _choices(self, logits: torch.Tensor, ids: torch.Tensor,
                 cfg: GenerationConfig, step: int):
        """Yield (token, log probability) for each expansion of one parent."""
        processor = self.logits_processor
        logits = processor.apply_temperature(logits.clone(), cfg.temperature)
        logits = processor.apply_repetition_penalty(logits, ids, cfg.repetition_penalty)
        logits = processor.apply_min_length_penalty(logits, step, cfg.min_length, cfg.eos_token_id)
        if cfg.strategy == "beam":
            k = min(2 * cfg.num_beams, logits.numel())
            values, tokens = torch.log_softmax(logits, dim=-1).topk(k)
            for token, value in zip(tokens.tolist(), values.tolist()):
                if value > -float("inf"):
                    yield token, value
            return

        if not torch.isfinite(logits).any():
            raise ValueError("no finite next token")
        if cfg.strategy == "greedy":
            yield logits.argmax().item(), 0.
            return
        unfiltered = logits.clone()
        if cfg.strategy == "top_k":
            logits = processor.top_k_filtering(logits, cfg.top_k)
        else:
            logits = processor.top_p_filtering(logits, cfg.top_p)
        probs = torch.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            warnings.warn("All tokens filtered out, falling back to argmax")
            token = unfiltered.masked_fill(~torch.isfinite(unfiltered), -torch.inf).argmax()
        else:
            token = torch.multinomial(probs, num_samples=1)
        yield token.item(), 0.

    def _advance(self, row: _Row, logits: torch.Tensor, cfg: GenerationConfig,
                 stops: List[List[int]], step: int) -> None:
        """Prune by score, retain the best completion, then follow parent indices."""
        candidates = []
        for parent, beam in enumerate(row.beams):
            history = row.ids[parent]
            if cfg.strategy == "beam":
                # Preserve the course beam penalty over generated tokens only.
                history = history[-step:] if step else history[:0]
            for token, logp in self._choices(logits[parent], history, cfg, step):
                suffix = beam.tokens + [token]
                trim = next(
                    (len(stop) for stop in stops if suffix[-len(stop):] == stop),
                    int(token == cfg.eos_token_id))
                child = BeamHypothesis(suffix, beam.score + logp, bool(trim), beam.committed)
                if child.is_finished:
                    if child.length_normalized_score > row.finished_score:
                        row.finished_score = child.length_normalized_score
                        row.finished = suffix[:-trim]
                else:
                    candidates.append((child, parent))

        # Live candidates have equal length. Stable ordering preserves tie breaks.
        candidates.sort(key=lambda item: item[0].score, reverse=True)
        live = candidates[:cfg.num_beams]
        if step + 1 == cfg.max_length:
            if live and live[0][0].length_normalized_score > row.finished_score:
                row.finished = live[0][0].tokens
            live = []
        elif row.finished is not None:
            # Log probabilities are nonpositive. Even perfect future steps
            # cannot beat a completion if this optimistic bound is too low.
            live = [(beam, p) for beam, p in live
                    if beam.normalized(beam.score, cfg.max_length) > row.finished_score]

        row.beams = [beam for beam, _ in live]
        if live:
            parents = row.ids.new_tensor([p for _, p in live], dtype=torch.long)
            tokens = row.ids.new_tensor([beam.tokens[-1] for beam, _ in live])
            row.ids = torch.cat([row.ids.index_select(0, parents), tokens.reshape(-1, 1)], dim=1)
        else:
            row.ids = row.ids.new_empty((0, 0))


# Convenience function
def generate(
    model,
    tokenizer,
    input_text: str,
    strategy: str = "greedy",
    max_length: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    num_beams: int = 1,
    repetition_penalty: float = 1.0,
    stop_sequences: List[str] = None,
    stream: bool = True,
    **kwargs
) -> Union[Iterator[str], str]:
    """
    High-level generation API

    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        input_text: Input text string
        strategy: Decoding strategy (greedy, beam, top_k, top_p)
        max_length: Maximum generation length
        temperature: Sampling temperature
        top_k: Top-k parameter
        top_p: Top-p parameter
        num_beams: Number of beams for beam search
        repetition_penalty: Repetition penalty
        stop_sequences: Stop sequences
        stream: Whether to stream output

    Returns:
        Iterator of text chunks if stream=True, else complete text
    """
    # Encode input
    input_ids = tokenizer.encode(input_text, return_tensors="pt")

    # Default to tokenizer IDs when present.
    for name in ("eos_token_id", "pad_token_id"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, int):
            kwargs.setdefault(name, value)
    config = GenerationConfig(
        strategy=strategy,
        max_length=max_length,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_beams=num_beams,
        repetition_penalty=repetition_penalty,
        stop_sequences=stop_sequences or [],
        stream=stream,
        **kwargs
    )

    # Generate
    generator = AdvancedGenerator(model, tokenizer)
    token_iter = generator.generate(input_ids, config)

    if stream:
        def text_stream():
            for token_id in token_iter:
                yield tokenizer.decode([token_id], skip_special_tokens=True)
        return text_stream()
    else:
        tokens = list(token_iter)
        return tokenizer.decode(tokens, skip_special_tokens=True)
