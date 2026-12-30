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


class TestDataCollatorBasic:
    """Basic functionality tests"""

    def test_simple_padding(self):
        """Test basic padding with two sequences of different lengths"""
        collator = DataCollator(padding_value=0, ignore_index=-100)

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result = collator(batch)

        # Check shapes
        assert result["input_ids"].shape == (2, 3)
        assert result["attention_mask"].shape == (2, 3)
        assert result["labels"].shape == (2, 3)

        # Check padding
        assert result["input_ids"][0].tolist() == [1, 2, 3]
        assert result["input_ids"][1].tolist() == [4, 5, 0]

        # Check attention masks
        assert result["attention_mask"][0].tolist() == [1, 1, 1]
        assert result["attention_mask"][1].tolist() == [1, 1, 0]

        # Check labels
        assert result["labels"][0].tolist() == [1, 2, 3]
        assert result["labels"][1].tolist() == [4, 5, -100]

    def test_no_padding_needed(self):
        """Test when all sequences have the same length"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5, 6], "labels": [4, 5, 6]}
        ]

        result = collator(batch)

        assert result["input_ids"].shape == (2, 3)
        assert result["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 1]]
        assert torch.all(result["attention_mask"] == 1)

    def test_single_example(self):
        """Test with a single example in the batch"""
        collator = DataCollator()

        batch = [{"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]}]

        result = collator(batch)

        assert result["input_ids"].shape == (1, 4)
        assert result["attention_mask"].shape == (1, 4)
        assert result["labels"].shape == (1, 4)
        assert result["attention_mask"][0].tolist() == [1, 1, 1, 1]

    def test_without_labels(self):
        """Test that collator works without labels"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3]},
            {"input_ids": [4, 5]}
        ]

        result = collator(batch)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" not in result
        assert result["input_ids"].shape == (2, 3)

    def test_custom_padding_value(self):
        """Test with custom padding value"""
        collator = DataCollator(padding_value=999, ignore_index=-1)

        batch = [
            {"input_ids": [1, 2], "labels": [1, 2]},
            {"input_ids": [3], "labels": [3]}
        ]

        result = collator(batch)

        assert result["input_ids"][1].tolist() == [3, 999]
        assert result["labels"][1].tolist() == [3, -1]

    def test_reproducibility(self):
        """Test that same input produces same output"""
        collator = DataCollator(padding_value=0, ignore_index=-100)

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result1 = collator(batch)
        result2 = collator(batch)

        assert torch.equal(result1["input_ids"], result2["input_ids"])
        assert torch.equal(result1["attention_mask"], result2["attention_mask"])
        assert torch.equal(result1["labels"], result2["labels"])


class TestDataCollatorDataTypes:
    """Test data type correctness"""

    def test_output_dtypes(self):
        """Verify output tensors have correct dtypes"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result = collator(batch)

        assert result["input_ids"].dtype == torch.long
        assert result["attention_mask"].dtype == torch.long
        assert result["labels"].dtype == torch.long

    def test_tensor_type(self):
        """Verify outputs are PyTorch tensors"""
        collator = DataCollator()

        batch = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}]

        result = collator(batch)

        assert isinstance(result["input_ids"], torch.Tensor)
        assert isinstance(result["attention_mask"], torch.Tensor)
        assert isinstance(result["labels"], torch.Tensor)


class TestDataCollatorEdgeCases:
    """Test edge cases and error handling"""

    def test_empty_batch_raises_error(self):
        """Empty batch should raise ValueError"""
        collator = DataCollator()

        with pytest.raises(ValueError, match="Cannot collate an empty batch"):
            collator([])

    def test_missing_input_ids_raises_error(self):
        """Missing input_ids should raise ValueError"""
        collator = DataCollator()

        batch = [{"labels": [1, 2, 3]}]

        with pytest.raises(ValueError, match="missing 'input_ids'"):
            collator(batch)

    def test_empty_input_ids_raises_error(self):
        """Empty input_ids should raise ValueError"""
        collator = DataCollator()

        batch = [{"input_ids": []}]

        with pytest.raises(ValueError, match="empty 'input_ids'"):
            collator(batch)

    def test_invalid_return_tensors(self):
        """Invalid return_tensors should raise ValueError"""
        with pytest.raises(ValueError, match="Only 'pt'"):
            DataCollator(return_tensors="np")

    def test_mixed_labels_presence(self):
        """Test batch where some examples have labels and others don't"""
        collator = DataCollator()

        # Any row declaring labels enables a full label tensor.
        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": []}  # Empty labels
        ]

        result = collator(batch)

        # Second example should be filled with ignore_index
        assert result["labels"].shape == result["input_ids"].shape == (2, 3)
        assert result["labels"][1].tolist() == [-100, -100, -100]


class TestFactoryFunction:
    """Test the factory function"""

    def test_create_data_collator(self):
        """Test factory function creates valid collator"""
        collator = create_data_collator(padding_value=1, ignore_index=-50)

        assert collator.padding_value == 1
        assert collator.ignore_index == -50
        assert collator.return_tensors == "pt"

        batch = [
            {"input_ids": [10, 20], "labels": [10, 20]},
            {"input_ids": [30], "labels": [30]}
        ]

        result = collator(batch)
        assert result["input_ids"][1].tolist() == [30, 1]
        assert result["labels"][1].tolist() == [30, -50]


class TestRealWorldScenario:
    """Test realistic scenarios from LLM training"""

    def test_bert_style_tokens(self):
        """Test with BERT-style tokens (CLS, SEP, etc.)"""
        collator = DataCollator(padding_value=0, ignore_index=-100)

        batch = [
            {
                "input_ids": [101, 2023, 2003, 102],  # [CLS] this is [SEP]
                "labels": [101, 2023, 2003, 102]
            },
            {
                "input_ids": [101, 7592, 102],  # [CLS] hello [SEP]
                "labels": [101, 7592, 102]
            },
            {
                "input_ids": [101, 2003, 1037, 3231, 102],  # [CLS] is a test [SEP]
                "labels": [101, 2003, 1037, 3231, 102]
            }
        ]

        result = collator(batch)

        # Max length should be 5
        assert result["input_ids"].shape == (3, 5)

        # Verify padding
        assert result["input_ids"][0].tolist() == [101, 2023, 2003, 102, 0]
        assert result["input_ids"][1].tolist() == [101, 7592, 102, 0, 0]
        assert result["input_ids"][2].tolist() == [101, 2003, 1037, 3231, 102]

        # Verify masks
        assert result["attention_mask"][0].tolist() == [1, 1, 1, 1, 0]
        assert result["attention_mask"][1].tolist() == [1, 1, 1, 0, 0]
        assert result["attention_mask"][2].tolist() == [1, 1, 1, 1, 1]

        # Verify labels
        assert result["labels"][0].tolist() == [101, 2023, 2003, 102, -100]
        assert result["labels"][1].tolist() == [101, 7592, 102, -100, -100]
        assert result["labels"][2].tolist() == [101, 2003, 1037, 3231, 102]

    def test_large_batch(self):
        """Test with a larger batch size"""
        collator = DataCollator()

        batch = [
            {"input_ids": list(range(i + 1)), "labels": list(range(i + 1))}
            for i in range(32)
        ]

        result = collator(batch)

        assert result["input_ids"].shape == (32, 32)  # Max length is 32
        assert result["attention_mask"].shape == (32, 32)
        assert result["labels"].shape == (32, 32)

        # Verify first example (length 1)
        assert result["attention_mask"][0][0] == 1
        assert result["attention_mask"][0][1] == 0

        # Verify last example (length 32)
        assert torch.all(result["attention_mask"][-1] == 1)


class TestDataCollatorAdvanced:
    """Advanced test cases not visible to candidates"""

    def test_very_long_sequences(self):
        """Test with sequences approaching max length (2048 tokens)"""
        collator = DataCollator()

        batch = [
            {"input_ids": list(range(2048)), "labels": list(range(2048))},
            {"input_ids": list(range(2000)), "labels": list(range(2000))},
            {"input_ids": list(range(1800)), "labels": list(range(1800))}
        ]

        result = collator(batch)

        assert result["input_ids"].shape == (3, 2048)
        assert result["attention_mask"][0].sum() == 2048
        assert result["attention_mask"][1].sum() == 2000
        assert result["attention_mask"][2].sum() == 1800

        # Verify padding positions
        assert result["input_ids"][1, 2047] == 0
        assert result["labels"][1, 2047] == -100

    def test_extreme_length_variance(self):
        """Test batch with extreme length differences"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1], "labels": [1]},
            {"input_ids": list(range(1000)), "labels": list(range(1000))}
        ]

        result = collator(batch)

        assert result["input_ids"].shape == (2, 1000)

        # First sequence should be heavily padded
        assert result["attention_mask"][0].sum() == 1
        assert result["attention_mask"][0, 0] == 1
        assert result["attention_mask"][0, 999] == 0

        # Second sequence should have no padding
        assert result["attention_mask"][1].sum() == 1000

    def test_large_batch_size(self):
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

    def test_numerical_stability(self):
        """Test with extreme token IDs"""
        collator = DataCollator()

        batch = [
            {"input_ids": [0, 1, 2**31 - 1], "labels": [0, 1, 2**31 - 1]},
            {"input_ids": [2**31 - 1, 0], "labels": [2**31 - 1, 0]}
        ]

        result = collator(batch)

        assert result["input_ids"].dtype == torch.long
        assert result["input_ids"][0, 2].item() == 2**31 - 1
        assert result["input_ids"][1, 0].item() == 2**31 - 1

    def test_labels_none_handling(self):
        """Test when labels key exists but value is None or empty"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": []},  # Empty labels
        ]

        result = collator(batch)

        # Second example should have all ignore_index
        assert result["labels"].shape == result["input_ids"].shape == (2, 3)
        assert result["labels"][1].tolist() == [-100, -100, -100]

    def test_deterministic_ordering(self):
        """Test that example order doesn't affect padding logic"""
        collator = DataCollator()

        batch1 = [
            {"input_ids": [1, 2], "labels": [1, 2]},
            {"input_ids": [3, 4, 5], "labels": [3, 4, 5]}
        ]

        batch2 = [
            {"input_ids": [3, 4, 5], "labels": [3, 4, 5]},
            {"input_ids": [1, 2], "labels": [1, 2]}
        ]

        result1 = collator(batch1)
        result2 = collator(batch2)

        # Both should have max_length 3
        assert result1["input_ids"].shape == (2, 3)
        assert result2["input_ids"].shape == (2, 3)

        # Check that padding is correct for each position
        assert result1["input_ids"][0].tolist() == [1, 2, 0]
        assert result2["input_ids"][1].tolist() == [1, 2, 0]


class TestDataCollatorPerformance:
    """Performance and efficiency tests"""

    def test_memory_efficiency(self):
        """Test that only necessary memory is allocated"""
        collator = DataCollator()

        # Batch with max length 10
        batch = [
            {"input_ids": list(range(10)), "labels": list(range(10))},
            {"input_ids": list(range(5)), "labels": list(range(5))}
        ]

        result = collator(batch)

        # Should pad to 10, not to global max (2048)
        assert result["input_ids"].shape == (2, 10)
        assert result["input_ids"].numel() == 20  # Not 2 * 2048

    def test_processing_speed(self):
        """Test that collation is reasonably fast"""
        collator = DataCollator()

        # Large batch
        batch = [
            {"input_ids": list(range(i % 100 + 1)), "labels": list(range(i % 100 + 1))}
            for i in range(128)
        ]

        start = time.time()
        for _ in range(10):
            result = collator(batch)
        elapsed = time.time() - start

        # Should process 10 batches in under 1 second
        assert elapsed < 1.0, f"Too slow: {elapsed:.3f}s for 10 batches"

    def test_no_unnecessary_copies(self):
        """Verify that tensors are created efficiently"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result = collator(batch)

        # Tensors should be contiguous for efficiency
        assert result["input_ids"].is_contiguous()
        assert result["attention_mask"].is_contiguous()
        assert result["labels"].is_contiguous()


class TestDataCollatorCorrectness:
    """Detailed correctness verification"""

    def test_attention_mask_label_alignment(self):
        """Verify attention_mask and labels are perfectly aligned"""
        collator = DataCollator()

        batch = [
            {"input_ids": [10, 20, 30], "labels": [10, 20, 30]},
            {"input_ids": [40, 50], "labels": [40, 50]},
            {"input_ids": [60], "labels": [60]}
        ]

        result = collator(batch)

        for i in range(len(batch)):
            mask = result["attention_mask"][i]
            labels = result["labels"][i]

            # Where mask is 0, labels should be ignore_index
            padding_positions = (mask == 0).nonzero(as_tuple=True)[0]
            for pos in padding_positions:
                assert labels[pos] == -100, f"Example {i}, position {pos}: label should be -100"

            # Where mask is 1, labels should NOT be ignore_index (unless originally)
            real_positions = (mask == 1).nonzero(as_tuple=True)[0]
            for pos in real_positions:
                # Should match original labels
                assert labels[pos] == batch[i]["labels"][pos.item()]

    def test_input_ids_padding_alignment(self):
        """Verify input_ids and attention_mask are perfectly aligned"""
        collator = DataCollator(padding_value=999)

        batch = [
            {"input_ids": [1, 2], "labels": [1, 2]},
            {"input_ids": [3, 4, 5, 6], "labels": [3, 4, 5, 6]}
        ]

        result = collator(batch)

        # First sequence needs 2 padding tokens
        assert result["input_ids"][0].tolist() == [1, 2, 999, 999]
        assert result["attention_mask"][0].tolist() == [1, 1, 0, 0]

        # Verify padding positions match
        for i in range(len(batch)):
            mask = result["attention_mask"][i]
            input_ids = result["input_ids"][i]

            padding_positions = (mask == 0).nonzero(as_tuple=True)[0]
            for pos in padding_positions:
                assert input_ids[pos] == 999

    def test_original_data_preservation(self):
        """Test that original sequences are preserved exactly"""
        collator = DataCollator()

        batch = [
            {"input_ids": [101, 2023, 2003, 1037, 3231, 102], "labels": [101, 2023, 2003, 1037, 3231, 102]},
            {"input_ids": [101, 7592, 102], "labels": [101, 7592, 102]}
        ]

        result = collator(batch)

        # First sequence should be unchanged (it's the longest)
        assert result["input_ids"][0].tolist() == batch[0]["input_ids"]
        assert result["labels"][0].tolist() == batch[0]["labels"]

        # Second sequence should preserve original tokens
        original_length = len(batch[1]["input_ids"])
        assert result["input_ids"][1][:original_length].tolist() == batch[1]["input_ids"]
        assert result["labels"][1][:original_length].tolist() == batch[1]["labels"]

    def test_batch_independence(self):
        """Test that processing one batch doesn't affect another"""
        collator = DataCollator()

        batch1 = [
            {"input_ids": [1, 2], "labels": [1, 2]},
            {"input_ids": [3], "labels": [3]}
        ]

        batch2 = [
            {"input_ids": [10, 20, 30, 40], "labels": [10, 20, 30, 40]},
            {"input_ids": [50, 60], "labels": [50, 60]}
        ]

        result1 = collator(batch1)
        result2 = collator(batch2)

        # Different max lengths
        assert result1["input_ids"].shape[1] == 2
        assert result2["input_ids"].shape[1] == 4

        # Results should be independent
        assert not torch.equal(result1["input_ids"], result2["input_ids"])


class TestDataCollatorRobustness:
    """Test robustness and error recovery"""

    def test_mixed_empty_labels(self):
        """Test when some examples have empty labels"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": []},
            {"input_ids": [6, 7, 8], "labels": [6, 7, 8]}
        ]

        result = collator(batch)

        # Middle example should have all ignore_index
        assert all(x == -100 for x in result["labels"][1].tolist())

    def test_single_token_sequences(self):
        """Test with minimal length sequences"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1], "labels": [1]},
            {"input_ids": [2], "labels": [2]},
            {"input_ids": [3], "labels": [3]}
        ]

        result = collator(batch)

        assert result["input_ids"].shape == (3, 1)
        assert torch.all(result["attention_mask"] == 1)
        assert result["input_ids"].tolist() == [[1], [2], [3]]

    def test_consistency_across_calls(self):
        """Test that multiple calls with same data produce identical results"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        results = [collator(batch) for _ in range(5)]

        # All results should be identical
        for i in range(1, 5):
            assert torch.equal(results[0]["input_ids"], results[i]["input_ids"])
            assert torch.equal(results[0]["attention_mask"], results[i]["attention_mask"])
            assert torch.equal(results[0]["labels"], results[i]["labels"])


class TestIntegrationWithTraining:
    """Test integration scenarios from real training pipelines"""

    def test_loss_computation_compatibility(self):
        """Test that output is compatible with PyTorch loss functions"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result = collator(batch)

        # Simulate loss computation
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

        # Create dummy logits
        batch_size, seq_len = result["input_ids"].shape
        vocab_size = 100
        logits = torch.randn(batch_size, seq_len, vocab_size)

        # This should not raise an error
        loss = loss_fn(logits.view(-1, vocab_size), result["labels"].view(-1))
        assert loss.item() >= 0

    def test_gradient_flow(self):
        """Test that tensors support gradient computation"""
        collator = DataCollator()

        batch = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]}
        ]

        result = collator(batch)

        # Convert to float for gradient test
        input_tensor = result["input_ids"].float().requires_grad_(True)
        output = input_tensor * 2

        # Should be able to compute gradients
        output.sum().backward()
        assert input_tensor.grad is not None


class TestMixedSupervisionRegression:
    def test_all_row_orders(self):
        examples = [
            {"input_ids": [0, 5, 6]},
            {"input_ids": [7, 8], "labels": [13, -7]},
            {"input_ids": [9], "labels": None},
            {"input_ids": [10, 11], "labels": []},
        ]
        expected = deepcopy(examples)
        collate = create_data_collator(padding_value=0, ignore_index=-7)
        for order in permutations(range(len(examples))):
            out = collate([examples[i] for i in order])
            assert set(out) == {"input_ids", "labels", "attention_mask"}
            assert all(t.shape == (4, 3) for t in out.values())
            for j, i in enumerate(order):
                row = examples[i]
                size = len(row["input_ids"])
                assert out["input_ids"][j].tolist() == row["input_ids"] + [0]*(3-size)
                assert out["attention_mask"][j].tolist() == [1]*size + [0]*(3-size)
                labels = [13, -7, -7] if i == 1 else [-7]*3
                assert out["labels"][j].tolist() == labels
        assert examples == expected

    @pytest.mark.parametrize("bad", [[11], [11, 12, 13], 7])
    @pytest.mark.parametrize("index", [0, 1])
    def test_reject_misaligned_supervision(self, bad, index):
        rows = [{"input_ids": [1, 2]}, {"input_ids": [3, 4]}]
        rows[index]["labels"] = bad
        with pytest.raises(ValueError, match=f"Example {index}: 'labels'"):
            DataCollator()(rows)

    def test_no_labels_vs_explicitly_unlabeled(self):
        collate = DataCollator()
        rows = [{"input_ids": [1]}, {"input_ids": [2, 3]}]
        assert "labels" not in collate(rows)
        rows[1]["labels"] = None
        out = collate(rows)
        assert out["labels"].tolist() == [[-100, -100], [-100, -100]]
        assert out["attention_mask"].tolist() == [[1, 0], [1, 1]]

    def test_ignored_rows_do_not_contribute_loss_or_gradients(self):
        batch = [{"input_ids": [1, 2]}, {"input_ids": [0], "labels": [1]}]
        targets = DataCollator()(batch)["labels"].flatten()
        logits = torch.zeros((4, 2), requires_grad=True)
        loss = torch.nn.functional.cross_entropy(logits, targets, ignore_index=-100)
        loss.backward()
        assert torch.allclose(loss, torch.log(torch.tensor(2.0)))
        assert torch.count_nonzero(logits.grad[[0, 1, 3]]) == 0
        assert logits.grad[2].tolist() == [0.5, -0.5]
