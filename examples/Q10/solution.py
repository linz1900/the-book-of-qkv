"""
Online Sequence Packing - Reference Solution

Strategy: First-Fit with Buffer Management
- Maintain a buffer of current tokens being packed
- Emit when buffer + new sample + EOS would exceed seq_len
- Track statistics incrementally for O(1) reporting
"""

from typing import List, Optional, Dict


class SequencePacker:
    """Online sequence packer for LLM training data."""

    def __init__(self, seq_len: int, eos_token_id: int):
        """
        Initialize the sequence packer.

        Args:
            seq_len: Fixed sequence length for packed outputs
            eos_token_id: Token ID used to separate samples
        """
        if type(seq_len) is not int or seq_len < 1:
            raise ValueError("seq_len must be positive")

        self.seq_len = seq_len
        self.eos_token_id = eos_token_id

        # Current packing buffer
        self.buffer: List[int] = []

        # Statistics tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_real_tokens = 0  # Excludes padding
        self.total_discarded_tokens = 0
        self.num_sequences_emitted = 0
        self.num_samples_packed = 0

    def add_sample(self, tokens: List[int]) -> Optional[List[int]]:
        """
        Add a sample to the packer.

        Args:
            tokens: List of token IDs for the sample

        Returns:
            Packed sequence of length seq_len if ready, None otherwise
        """
        if not tokens:
            return None

        self.total_input_tokens += len(tokens)

        # Handle oversized samples
        if len(tokens) > self.seq_len:
            # Discard tokens that exceed seq_len
            self.total_discarded_tokens += len(tokens) - self.seq_len
            tokens = tokens[:self.seq_len]

        # Calculate space needed: tokens + EOS (if buffer not empty)
        eos_needed = 1 if self.buffer else 0
        space_needed = len(tokens) + eos_needed

        # Check if adding this sample would exceed seq_len
        if self.buffer and len(self.buffer) + space_needed > self.seq_len:
            # Emit current buffer before adding new sample
            packed_seq = self._emit_buffer()

            # Start new buffer with current sample
            self.buffer = tokens.copy()
            self.num_samples_packed += 1

            return packed_seq

        # Add sample to buffer
        if self.buffer:
            self.buffer.append(self.eos_token_id)
        self.buffer.extend(tokens)
        self.num_samples_packed += 1

        # Check if buffer is exactly seq_len
        if len(self.buffer) == self.seq_len:
            return self._emit_buffer()

        # Check if buffer is over seq_len (shouldn't happen with correct logic)
        if len(self.buffer) > self.seq_len:
            # This is a safety check - truncate and emit
            packed_seq = self._emit_buffer()
            return packed_seq

        return None

    def flush(self) -> Optional[List[int]]:
        """
        Flush remaining samples in buffer.

        Returns:
            Padded sequence of length seq_len, or None if buffer is empty
        """
        if not self.buffer:
            return None

        return self._emit_buffer()

    def _emit_buffer(self) -> List[int]:
        """
        Emit current buffer as a packed sequence.

        Returns:
            Packed sequence of exactly seq_len
        """
        if not self.buffer:
            raise RuntimeError("Cannot emit empty buffer")

        # Pad to seq_len
        packed = self.buffer.copy()
        if len(packed) > self.seq_len:
            # Truncate if somehow exceeded
            self.total_discarded_tokens += len(packed) - self.seq_len
            packed = packed[:self.seq_len]
        elif len(packed) < self.seq_len:
            # Pad with EOS tokens
            packed.extend([self.eos_token_id] * (self.seq_len - len(packed)))

        # Update statistics
        real_tokens = len(self.buffer)
        self.total_real_tokens += real_tokens
        self.total_output_tokens += self.seq_len
        self.num_sequences_emitted += 1

        # Clear buffer
        self.buffer = []

        return packed

    def get_stats(self) -> Dict[str, float]:
        """
        Get packing statistics.

        Returns:
            Dictionary with:
            - packing_efficiency: ratio of real tokens to total output capacity
            - discard_ratio: ratio of discarded tokens to total input tokens
            - avg_samples_per_sequence: average samples packed per sequence
        """
        packing_efficiency = 0.0
        if self.total_output_tokens > 0:
            packing_efficiency = self.total_real_tokens / self.total_output_tokens

        discard_ratio = 0.0
        if self.total_input_tokens > 0:
            discard_ratio = self.total_discarded_tokens / self.total_input_tokens

        avg_samples_per_sequence = 0.0
        if self.num_sequences_emitted > 0:
            avg_samples_per_sequence = self.num_samples_packed / self.num_sequences_emitted

        return {
            'packing_efficiency': packing_efficiency,
            'discard_ratio': discard_ratio,
            'avg_samples_per_sequence': avg_samples_per_sequence
        }


# Alternative Strategy: Best-Fit with Small Buffer
class SequencePackerBestFit:
    """
    Best-fit strategy with a small lookahead buffer.

    Maintains multiple partial sequences and selects best fit for incoming samples.
    Better packing efficiency at cost of higher latency and memory.
    """

    def __init__(self, seq_len: int, eos_token_id: int, max_buffers: int = 4):
        """
        Initialize best-fit packer.

        Args:
            seq_len: Fixed sequence length
            eos_token_id: Token for separation
            max_buffers: Maximum number of partial sequences to maintain
        """
        if any(type(x) is not int or x < 1 for x in (seq_len, max_buffers)):
            raise ValueError("positive integer length and buffer count required")
        self.seq_len = seq_len
        self.eos_token_id = eos_token_id
        self.max_buffers = max_buffers

        # List of partial sequences
        self.buffers: List[List[int]] = []

        # Statistics
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_real_tokens = 0
        self.total_discarded_tokens = 0
        self.num_sequences_emitted = 0
        self.num_samples_packed = 0

    def add_sample(self, tokens: List[int]) -> Optional[List[int]]:
        """Add sample using best-fit strategy."""
        if not tokens:
            return None

        self.total_input_tokens += len(tokens)

        # Handle oversized
        if len(tokens) > self.seq_len:
            self.total_discarded_tokens += len(tokens) - self.seq_len
            tokens = tokens[:self.seq_len]

        # Find best fitting buffer
        best_idx = -1
        best_waste = self.seq_len + 1

        for idx, buf in enumerate(self.buffers):
            eos_cost = 1 if buf else 0
            space_needed = len(tokens) + eos_cost
            available = self.seq_len - len(buf)

            if space_needed <= available:
                waste = available - space_needed
                if waste < best_waste:
                    best_waste = waste
                    best_idx = idx

        # If found a fit
        if best_idx >= 0:
            buf = self.buffers[best_idx]
            if buf:
                buf.append(self.eos_token_id)
            buf.extend(tokens)
            self.num_samples_packed += 1

            # If buffer is full, emit it
            if len(buf) == self.seq_len:
                packed = self._emit_buffer_at(best_idx)
                return packed

            return None

        # No fit found, create new buffer
        if len(self.buffers) < self.max_buffers:
            self.buffers.append(tokens.copy())
            self.num_samples_packed += 1
            return None

        # Max buffers reached, emit oldest
        packed = self._emit_buffer_at(0)
        self.buffers.append(tokens.copy())
        self.num_samples_packed += 1
        return packed

    def flush(self) -> Optional[List[int]]:
        """Flush all buffers."""
        if not self.buffers:
            return None
        return self._emit_buffer_at(0)

    def _emit_buffer_at(self, idx: int) -> List[int]:
        """Emit buffer at index."""
        buf = self.buffers.pop(idx)

        # Pad
        packed = buf.copy()
        if len(packed) < self.seq_len:
            packed.extend([self.eos_token_id] * (self.seq_len - len(packed)))

        # Update stats
        self.total_real_tokens += len(buf)
        self.total_output_tokens += self.seq_len
        self.num_sequences_emitted += 1

        return packed

    def get_stats(self) -> Dict[str, float]:
        """Get statistics."""
        packing_efficiency = 0.0
        if self.total_output_tokens > 0:
            packing_efficiency = self.total_real_tokens / self.total_output_tokens

        discard_ratio = 0.0
        if self.total_input_tokens > 0:
            discard_ratio = self.total_discarded_tokens / self.total_input_tokens

        avg_samples_per_sequence = 0.0
        if self.num_sequences_emitted > 0:
            avg_samples_per_sequence = self.num_samples_packed / self.num_sequences_emitted

        return {
            'packing_efficiency': packing_efficiency,
            'discard_ratio': discard_ratio,
            'avg_samples_per_sequence': avg_samples_per_sequence
        }
