"""
Smart Dynamic Batching Solution

Core Strategy:
1. Sort prompts by length (track original indices)
2. Group consecutive prompts into batches of max_batch_size
3. Process each batch with minimal padding
4. Restore original order before returning

Time Complexity: O(n log n) for sorting + O(n) for processing
Space Complexity: O(n) for storing intermediate results
"""

from typing import List, Tuple


class DynamicBatcher:
    def __init__(self, max_batch_size: int, max_length: int):
        """
        Args:
            max_batch_size: Maximum number of prompts in a single batch
            max_length: Maximum sequence length (prompts longer than this are truncated)
        """
        if any(type(v) is not int or v <= 0 for v in (max_batch_size, max_length)):
            raise ValueError("positive batch size and max length required")
        self.max_batch_size = max_batch_size
        self.max_length = max_length
        self.pad_token_id = 0  # Standard padding token

    def tokenize(self, text: str) -> List[int]:
        """
        Simple character-based tokenization.
        Each character becomes a token (ord value).

        Args:
            text: Input string

        Returns:
            List of token IDs (character codes)
        """
        tokens = [ord(c) for c in text[:self.max_length]]
        return tokens

    def detokenize(self, tokens: List[int], valid_length=None) -> str:
        """
        Convert tokens back to text.
        Remove padding tokens.

        Args:
            tokens: List of token IDs

        Returns:
            Decoded string
        """
        # The mock forward reverses right padding into a known prefix.
        # Without a length, treat the input as an unpadded token sequence.
        if valid_length is not None:
            if type(valid_length) is not int or not 0 <= valid_length <= len(tokens):
                raise ValueError("invalid output length")
            tokens = tokens[len(tokens)-valid_length:]
        return ''.join(chr(t) for t in tokens)

    def pad_batch(self, batch_tokens: List[List[int]]) -> List[List[int]]:
        """
        Pad a batch to the maximum length in the batch.

        Args:
            batch_tokens: List of tokenized sequences

        Returns:
            Padded batch (all sequences same length)
        """
        if not batch_tokens:
            return []

        max_len = max(len(tokens) for tokens in batch_tokens)
        padded = []

        for tokens in batch_tokens:
            padding_needed = max_len - len(tokens)
            padded_tokens = tokens + [self.pad_token_id] * padding_needed
            padded.append(padded_tokens)

        return padded

    def process_batch(self, prompts: List[str]) -> List[str]:
        """
        Process prompts with dynamic batching.

        Strategy:
        1. Tokenize and track original indices
        2. Sort by length (ascending)
        3. Create batches of similar lengths
        4. Process each batch
        5. Restore original order

        Args:
            prompts: List of input prompt strings

        Returns:
            List of processed results in the same order as input
        """
        if not prompts:
            return []

        # Step 1: Tokenize and create (index, tokens, original_text) tuples
        indexed_data = []
        for idx, prompt in enumerate(prompts):
            tokens = self.tokenize(prompt)
            indexed_data.append((idx, tokens, prompt))

        # Step 2: Sort by token length for efficient batching
        # This groups similar-length prompts together, minimizing padding
        sorted_data = sorted(indexed_data, key=lambda x: len(x[1]))

        # Step 3: Create batches and process
        results = {}  # Store results with original index as key

        batch_start = 0
        while batch_start < len(sorted_data):
            # Get next batch (up to max_batch_size prompts)
            batch_end = min(batch_start + self.max_batch_size, len(sorted_data))
            batch = sorted_data[batch_start:batch_end]

            # Extract tokens and indices
            indices = [item[0] for item in batch]
            batch_tokens = [item[1] for item in batch]

            # Pad batch to maximum length within this batch
            padded_batch = self.pad_batch(batch_tokens)

            # Process through mock LLM
            outputs = self.mock_llm_forward(padded_batch)

            # Detokenize and store with original index
            for idx, raw, output_tokens in zip(indices, batch_tokens, outputs):
                results[idx] = self.detokenize(output_tokens, len(raw))

            batch_start = batch_end

        # Step 4: Restore original order
        ordered_results = [results[i] for i in range(len(prompts))]

        return ordered_results

    def mock_llm_forward(self, batch_tokens: List[List[int]]) -> List[List[int]]:
        """
        Mock LLM forward pass. DO NOT modify this function.
        Simulates token generation by reversing the input tokens.

        Args:
            batch_tokens: List of tokenized sequences (already padded)

        Returns:
            List of output token sequences
        """
        return [tokens[::-1] for tokens in batch_tokens]


# Alternative Solution: Adaptive Batch Sizing
class AdaptiveDynamicBatcher(DynamicBatcher):
    """
    Enhanced version with adaptive batch sizing based on sequence length.

    Strategy: Use larger batches for short sequences, smaller batches for long sequences.
    This balances throughput and padding overhead.
    """

    def __init__(self, max_batch_size: int, max_length: int, length_threshold: int = 512):
        super().__init__(max_batch_size, max_length)
        if type(length_threshold) is not int or length_threshold <= 0:
            raise ValueError("length threshold must be a positive integer")
        self.length_threshold = length_threshold

    def get_adaptive_batch_size(self, seq_length: int) -> int:
        """
        Calculate adaptive batch size based on sequence length.

        Shorter sequences can have larger batches without much padding overhead.
        Longer sequences should have smaller batches to reduce padding.

        Args:
            seq_length: Length of the sequence

        Returns:
            Adaptive batch size
        """
        if seq_length <= self.length_threshold // 4:
            return self.max_batch_size
        elif seq_length <= self.length_threshold // 2:
            return max(1, self.max_batch_size // 2)
        elif seq_length <= self.length_threshold:
            return max(1, self.max_batch_size // 4)
        else:
            return 1  # Process very long sequences individually

    def process_batch(self, prompts: List[str]) -> List[str]:
        """
        Process prompts with adaptive dynamic batching.

        Args:
            prompts: List of input prompt strings

        Returns:
            List of processed results in the same order as input
        """
        if not prompts:
            return []

        # Tokenize and track indices
        indexed_data = []
        for idx, prompt in enumerate(prompts):
            tokens = self.tokenize(prompt)
            indexed_data.append((idx, tokens, prompt))

        # Sort by length
        sorted_data = sorted(indexed_data, key=lambda x: len(x[1]))

        results = {}

        batch_start = 0
        while batch_start < len(sorted_data):
            # Get adaptive batch size based on current sequence length
            current_length = len(sorted_data[batch_start][1])
            adaptive_size = self.get_adaptive_batch_size(current_length)

            # Create batch
            batch_end = min(batch_start + adaptive_size, len(sorted_data))
            batch = sorted_data[batch_start:batch_end]

            # Process batch
            indices = [item[0] for item in batch]
            batch_tokens = [item[1] for item in batch]

            padded_batch = self.pad_batch(batch_tokens)
            outputs = self.mock_llm_forward(padded_batch)

            for idx, raw, output_tokens in zip(indices, batch_tokens, outputs):
                results[idx] = self.detokenize(output_tokens, len(raw))

            batch_start = batch_end

        # Restore original order
        ordered_results = [results[i] for i in range(len(prompts))]

        return ordered_results


def calculate_padding_ratio(prompts: List[str], batcher: DynamicBatcher) -> float:
    """
    Calculate padding efficiency metric.

    Args:
        prompts: Input prompts
        batcher: DynamicBatcher instance

    Returns:
        Padding ratio (total_padding / total_actual_tokens)
    """
    lengths = sorted(len(batcher.tokenize(prompt)) for prompt in prompts)
    total = sum(lengths)
    if not total:
        return 0.0
    start = padded = 0
    while start < len(lengths):
        width = (batcher.get_adaptive_batch_size(lengths[start])
                 if isinstance(batcher, AdaptiveDynamicBatcher) else batcher.max_batch_size)
        group = lengths[start:start+width]
        padded += len(group)*group[-1] - sum(group)
        start += len(group)
    return padded/total
