"""Q09 regression suite, adapted from JonnesLin/mle-leetcode.
Copyright (c) 2026 MLE-Leetcode Contributors. CC BY-SA 4.0.
See ../../editorial/history/Q09.md for upstream attribution and changes.
"""
from copy import deepcopy
from itertools import permutations
import random
import time

import torch
import pytest
from solution import DataCollator, create_data_collator


def test_mixed_labels_presence():
        """Test batch where some examples have labels and others don't"""
        collator = DataCollator()

        # Any row declaring labels enables a full label tensor.
        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": []}  # Empty labels
        ]

        result = collator(batch)

        assert result["labels"][0].tolist() == [1, 2, 3]
        reverse = collator([{"input_ids": [4, 5]}, batch[0]])
        assert reverse["labels"].tolist() == [[-100]*3, [1, 2, 3]]

        # Second example should be filled with ignore_index
        assert result["labels"].shape == result["input_ids"].shape == (2, 3)
        assert result["labels"][1].tolist() == [-100, -100, -100]

def test_large_batch_size():
        """Test with maximum batch size (128)"""
        collator = DataCollator()

        rng = random.Random(42)
        batch = []
        for _ in range(128):
            length = rng.randint(10, 100)
            batch.append({"input_ids": list(range(length)),
                          "labels": list(range(length))})

        result = collator(batch)

        assert result["input_ids"].shape[0] == 128
        assert result["attention_mask"].shape[0] == 128
        assert result["labels"].shape[0] == 128

        # Verify each example
        for i in range(128):
            original_length = len(batch[i]["input_ids"])
            assert result["attention_mask"][i].sum() == original_length
            assert result["labels"][i, :original_length].tolist() == batch[i]["labels"]
            assert result["labels"][i, original_length:].eq(-100).all()

def test_labels_none_handling():
        """Test when labels key exists but value is None or empty"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": []},  # Empty labels
        ]

        result = collator(batch)

        batch[1]["labels"] = None
        with_none = collator(batch)
        assert with_none["labels"].tolist() == [[1, 2, 3], [-100]*3]
        # Second example should have all ignore_index
        assert result["labels"].shape == result["input_ids"].shape == (2, 3)
        assert result["labels"][1].tolist() == [-100, -100, -100]
