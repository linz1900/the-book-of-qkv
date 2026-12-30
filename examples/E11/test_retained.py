"""Tests adapted for pytest from Q10, eval_script_private.py.
JonnesLin / mle-leetcode · © 2026 MLE-Leetcode Contributors.
https://github.com/JonnesLin/mle-leetcode/tree/490385044b103e4dd599150183e14b05d00c9ab3
CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/
Merged for local use, omitting standalone runners and superseded cases.
Set RUN_LARGE=1 for high-memory or long-running cases.
"""

import os
import pytest


# eval_script_private.py
import unittest
import random
from typing import List
from solution import SequencePacker


class TestPackingCorrectness(unittest.TestCase):
    """Advanced correctness tests."""

    def test_eos_separation_correctness(self):
        """Verify EOS tokens correctly separate samples."""
        packer = SequencePacker(seq_len=20, eos_token_id=99)
        samples = [[1, 2], [3, 4, 5], [6], [7, 8, 9, 10]]
        for sample in samples:
            packer.add_sample(sample)
        result = packer.flush()
        reconstructed = []
        current = []
        for token in result:
            if token == 99:
                if current:
                    reconstructed.append(current)
                    current = []
            else:
                current.append(token)
        if current:
            reconstructed.append(current)
        self.assertEqual(len(reconstructed), len(samples))
        for original, recon in zip(samples, reconstructed):
            self.assertEqual(original, recon)

    def test_no_data_loss(self):
        """Verify no tokens are lost during packing."""
        packer = SequencePacker(seq_len=50, eos_token_id=0)
        all_tokens = []
        packed_sequences = []
        for i in range(100):
            sample = list(range(i * 10 + 1, i * 10 + 6))
            all_tokens.extend(sample)
            result = packer.add_sample(sample)
            if result:
                packed_sequences.append(result)
        final = packer.flush()
        if final:
            packed_sequences.append(final)
        packed_tokens = []
        for seq in packed_sequences:
            for token in seq:
                if token != 0:
                    packed_tokens.append(token)
        self.assertEqual(sorted(all_tokens), sorted(packed_tokens))

    def test_exact_length_enforcement(self):
        """Verify all emitted sequences are exactly seq_len."""
        packer = SequencePacker(seq_len=128, eos_token_id=0)
        random.seed(42)
        for _ in range(1000):
            sample_len = random.randint(1, 200)
            sample = [random.randint(1, 1000) for _ in range(sample_len)]
            result = packer.add_sample(sample)
            if result:
                self.assertEqual(len(result), 128)
        final = packer.flush()
        if final:
            self.assertEqual(len(final), 128)

    def test_oversized_sample_handling(self):
        """Test various oversized sample scenarios."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)
        result = packer.add_sample([1] * 20)
        self.assertEqual(len(result), 10)
        self.assertEqual(result, [1] * 10)
        stats = packer.get_stats()
        self.assertEqual(stats['discard_ratio'], 0.5)
        packer2 = SequencePacker(seq_len=10, eos_token_id=0)
        result = packer2.add_sample([2] * 11)
        self.assertEqual(len(result), 10)
        stats2 = packer2.get_stats()
        self.assertAlmostEqual(stats2['discard_ratio'], 1 / 11, places=3)


class TestPackingEfficiency(unittest.TestCase):
    """Test packing efficiency metrics."""

    def test_uniform_distribution_efficiency(self):
        """Test efficiency with uniformly distributed sample lengths."""
        packer = SequencePacker(seq_len=512, eos_token_id=0)
        random.seed(100)
        for _ in range(1000):
            sample_len = random.randint(50, 100)
            sample = [random.randint(1, 10000) for _ in range(sample_len)]
            packer.add_sample(sample)
        packer.flush()
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.85)

    def test_worst_case_efficiency(self):
        """Test worst-case scenario: samples just over seq_len/2."""
        packer = SequencePacker(seq_len=100, eos_token_id=0)
        for _ in range(50):
            packer.add_sample([1] * 51)
        packer.flush()
        stats = packer.get_stats()
        self.assertLess(stats['packing_efficiency'], 0.55)
        self.assertGreater(stats['packing_efficiency'], 0.5)

    def test_best_case_efficiency(self):
        """Test best-case: samples that fit perfectly."""
        packer = SequencePacker(seq_len=100, eos_token_id=0)
        for _ in range(100):
            packer.add_sample([1] * 49)
        packer.flush()
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.95)


class TestStatisticalAccuracy(unittest.TestCase):
    """Test accuracy of statistical tracking."""

    def test_discard_ratio_accuracy(self):
        """Verify discard ratio is calculated correctly."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)
        packer.add_sample([1] * 50)
        packer.add_sample([2] * 50)
        stats = packer.get_stats()
        self.assertAlmostEqual(stats['discard_ratio'], 0.8, places=2)

    def test_avg_samples_accuracy(self):
        """Verify average samples per sequence."""
        packer = SequencePacker(seq_len=20, eos_token_id=0)
        for i in range(1, 6):
            result = packer.add_sample([i] * 3)
            if result:
                break
        packer.add_sample([6] * 3)
        packer.add_sample([7] * 3)
        packer.flush()
        stats = packer.get_stats()
        self.assertAlmostEqual(stats['avg_samples_per_sequence'], 3.5, places=2)

    def test_efficiency_with_multiple_flushes(self):
        """Test efficiency calculation across multiple sequences."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)
        packer.add_sample([1, 2, 3])
        packer.add_sample([4, 5])
        packer.add_sample([6, 7, 8])
        packer.add_sample([9, 10, 11, 12, 13])
        packer.flush()
        stats = packer.get_stats()
        self.assertAlmostEqual(stats['packing_efficiency'], 0.75, places=2)


class TestRealisticScenarios(unittest.TestCase):
    """Test realistic LLM training scenarios."""

    def test_variable_length_documents(self):
        """Simulate real document length distribution."""
        packer = SequencePacker(seq_len=2048, eos_token_id=0)
        random.seed(123)
        lengths = []
        for _ in range(10000):
            length = int(random.expovariate(1 / 300))
            length = max(1, min(length, 4000))
            lengths.append(length)
        packed_count = 0
        for length in lengths:
            sample = [random.randint(1, 50000) for _ in range(length)]
            result = packer.add_sample(sample)
            if result:
                packed_count += 1
        packer.flush()
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.7)
        self.assertLess(stats['discard_ratio'], 0.3)
        self.assertGreater(packed_count, 0)

    def test_streaming_scenario(self):
        """Test continuous streaming without full dataset knowledge."""
        packer = SequencePacker(seq_len=512, eos_token_id=1)
        random.seed(456)
        total_emitted = 0
        for i in range(100000):
            sample_len = random.randint(10, 200)
            sample = [random.randint(2, 10000) for _ in range(sample_len)]
            result = packer.add_sample(sample)
            if result:
                total_emitted += 1
                self.assertEqual(len(result), 512)
        packer.flush()
        self.assertGreater(total_emitted, 10000)
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.75)

    def test_mixed_language_tokens(self):
        """Test with varying token ranges (like multilingual data)."""
        packer = SequencePacker(seq_len=256, eos_token_id=0)
        for _ in range(1000):
            sample1 = [random.randint(100, 5000) for _ in range(random.randint(20, 80))]
            packer.add_sample(sample1)
            sample2 = [random.randint(5000, 50000) for _ in range(random.randint(10, 40))]
            packer.add_sample(sample2)
        packer.flush()
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.6)
        self.assertEqual(stats['discard_ratio'], 0.0)


class TestPerformance(unittest.TestCase):
    """Performance and scalability tests."""

    @pytest.mark.skipif(os.getenv('RUN_LARGE') != '1', reason='high memory or long run, set RUN_LARGE=1')
    def test_large_scale_processing(self):
        """Test processing 1M samples."""
        packer = SequencePacker(seq_len=1024, eos_token_id=0)
        random.seed(789)
        for _ in range(1000000):
            sample_len = random.randint(1, 500)
            sample = [random.randint(1, 32000) for _ in range(sample_len)]
            packer.add_sample(sample)
        packer.flush()
        stats = packer.get_stats()
        self.assertGreater(stats['packing_efficiency'], 0.5)

    def test_memory_efficiency(self):
        """Verify buffer doesn't grow unbounded."""
        packer = SequencePacker(seq_len=100, eos_token_id=0)
        for i in range(10000):
            packer.add_sample([i % 100])
        self.assertLessEqual(len(packer.buffer), 100)
