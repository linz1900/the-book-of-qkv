"""
Dynamic Padding Data Collator Implementation

This module implements a data collator for LLM training that handles:
- Dynamic padding to batch max length
- Attention mask generation
- Labels with ignore_index for padding positions
- Reproducible and deterministic behavior
"""

import torch
from typing import List, Dict, Any, Union, Optional


class DataCollator:
    """
    Data collator for dynamic padding with attention masks and labels.

    This collator efficiently handles variable-length sequences by:
    1. Finding the maximum length in the current batch
    2. Padding all sequences to that length
    3. Generating attention masks (1 for real tokens, 0 for padding)
    4. Applying ignore_index to padded positions in labels

    Args:
        padding_value: Value to use for padding input_ids (default: 0)
        ignore_index: Value to use for padding labels (default: -100)
        return_tensors: Return type, "pt" for PyTorch tensors (default: "pt")

    Example:
        >>> collator = DataCollator(padding_value=0, ignore_index=-100)
        >>> batch = [
        ...     {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
        ...     {"input_ids": [4, 5], "labels": [4, 5]}
        ... ]
        >>> result = collator(batch)
        >>> result["input_ids"].shape
        torch.Size([2, 3])
    """

    def __init__(
        self,
        padding_value: int = 0,
        ignore_index: int = -100,
        return_tensors: str = "pt"
    ):
        """
        Initialize the DataCollator.

        Args:
            padding_value: Value to pad input_ids with
            ignore_index: Value to pad labels with (ignored in loss computation)
            return_tensors: Format for return values ("pt" for PyTorch)

        Raises:
            ValueError: If return_tensors is not "pt"
        """
        if return_tensors != "pt":
            raise ValueError(f"Only 'pt' (PyTorch) is supported, got '{return_tensors}'")

        self.padding_value = padding_value
        self.ignore_index = ignore_index
        self.return_tensors = return_tensors

    def __call__(self, examples: List[Dict[str, Optional[List[int]]]]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of examples with dynamic padding.

        Args:
            examples: List of dictionaries, each containing:
                - "input_ids": List of token ids (required)
                - "labels": A parallel list of label ids (optional). If any
                  row declares labels, rows with missing, None or empty labels
                  are ignored across the full padded width.

        Returns:
            Dictionary containing:
                - "input_ids": Tensor of shape (batch_size, max_length)
                - "attention_mask": Tensor of shape (batch_size, max_length)
                - "labels": Tensor of shape (batch_size, max_length) if present

        Raises:
            ValueError: For an empty batch, missing or empty input_ids,
                or nonempty labels with a different token count.
        """
        if not examples:
            raise ValueError("Cannot collate an empty batch")

        # Validate that all examples have input_ids
        for i, example in enumerate(examples):
            if "input_ids" not in example:
                raise ValueError(f"Example {i} is missing 'input_ids'")
            if not example["input_ids"]:
                raise ValueError(f"Example {i} has empty 'input_ids'")

        # Step 1: Find maximum sequence length in this batch
        # This is the key to "dynamic" padding - we only pad to batch max, not global max
        max_length = max(len(example["input_ids"]) for example in examples)

        # Check the entire batch before stacking, independent of row order.
        has_labels = any("labels" in example for example in examples)
        for i, example in enumerate(examples):
            labels = example.get("labels")
            if labels is None or labels == []:
                continue
            if not isinstance(labels, list) or len(labels) != len(example["input_ids"]):
                raise ValueError(
                    f"Example {i}: 'labels' must align with 'input_ids' "
                    "or be missing, None or an empty list"
                )

        # Step 3: Initialize output lists
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = [] if has_labels else None

        # Step 4: Process each example
        for example in examples:
            input_ids = example["input_ids"]
            seq_length = len(input_ids)
            padding_length = max_length - seq_length

            # Pad input_ids
            # Original: [1, 2, 3] -> Padded: [1, 2, 3, 0, 0] if max_length=5
            padded_input_ids = input_ids + [self.padding_value] * padding_length
            batch_input_ids.append(padded_input_ids)

            # Generate attention_mask
            # 1 for real tokens, 0 for padding
            # [1, 1, 1, 0, 0] for the example above
            attention_mask = [1] * seq_length + [0] * padding_length
            batch_attention_mask.append(attention_mask)

            # Pad labels if present
            if has_labels:
                labels = example.get("labels", [])
                if labels:
                    # Pad with ignore_index so loss computation ignores padding
                    padded_labels = labels + [self.ignore_index] * padding_length
                else:
                    # If labels is empty or missing, fill with ignore_index
                    padded_labels = [self.ignore_index] * max_length
                batch_labels.append(padded_labels)

        # Step 5: Convert to tensors
        # Using torch.tensor ensures reproducibility (same input -> same output)
        result = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long)
        }

        if has_labels:
            result["labels"] = torch.tensor(batch_labels, dtype=torch.long)

        return result


def create_data_collator(
    padding_value: int = 0,
    ignore_index: int = -100
) -> DataCollator:
    """
    Factory function to create a DataCollator instance.

    Args:
        padding_value: Value to pad input_ids with
        ignore_index: Value to pad labels with

    Returns:
        Configured DataCollator instance
    """
    return DataCollator(
        padding_value=padding_value,
        ignore_index=ignore_index,
        return_tensors="pt"
    )


if __name__ == "__main__":
    # Quick demonstration
    print("=== DataCollator Demo ===\n")

    collator = DataCollator(padding_value=0, ignore_index=-100)

    # Example batch with variable lengths
    batch = [
        {
            "input_ids": [101, 2023, 2003, 102],
            "labels": [101, 2023, 2003, 102]
        },
        {
            "input_ids": [101, 7592, 102],
            "labels": [101, 7592, 102]
        },
        {
            "input_ids": [101, 2003, 1037, 3231, 102],
            "labels": [101, 2003, 1037, 3231, 102]
        }
    ]

    result = collator(batch)

    print("Input batch sizes:", [len(ex["input_ids"]) for ex in batch])
    print("\nOutput shapes:")
    for key, tensor in result.items():
        print(f"  {key}: {tensor.shape}")

    print("\nPadded input_ids:")
    print(result["input_ids"])

    print("\nAttention masks:")
    print(result["attention_mask"])

    print("\nPadded labels:")
    print(result["labels"])

    # Verify padding alignment
    print("\n=== Verification ===")
    for i in range(len(batch)):
        mask = result["attention_mask"][i]
        num_real_tokens = mask.sum().item()
        print(f"Example {i}: {num_real_tokens} real tokens (expected: {len(batch[i]['input_ids'])})")
        assert num_real_tokens == len(batch[i]["input_ids"]), "Mask mismatch!"

    print("\nAll checks passed!")
