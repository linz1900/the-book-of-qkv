"""
Public test cases for Online Sequence Packing.

Tests basic functionality and edge cases that candidates should handle.
"""

import unittest
from solution import SequencePacker


class TestSequencePacker(unittest.TestCase):
    """Public test cases for sequence packing."""

    def test_basic_packing(self):
        """Test basic packing of multiple samples."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        # Add samples that fit exactly
        result1 = packer.add_sample([1, 2, 3])
        self.assertIsNone(result1)

        result2 = packer.add_sample([4, 5])
        self.assertIsNone(result2)

        result3 = packer.add_sample([6, 7, 8])
        # Buffer: [1,2,3] + [0] + [4,5] + [0] + [6,7,8] = 10 tokens
        self.assertIsNotNone(result3)
        self.assertEqual(len(result3), 10)
        self.assertEqual(result3, [1, 2, 3, 0, 4, 5, 0, 6, 7, 8])

    def test_flush_with_padding(self):
        """Test flush adds padding correctly."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        packer.add_sample([1, 2, 3])
        result = packer.flush()

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 10)
        self.assertEqual(result[:3], [1, 2, 3])
        self.assertEqual(result[3:], [0] * 7)  # Padding

    def test_empty_flush(self):
        """Test flush on empty buffer returns None."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)
        result = packer.flush()
        self.assertIsNone(result)

    def test_oversized_sample_truncation(self):
        """Test that oversized samples are handled."""
        packer = SequencePacker(seq_len=5, eos_token_id=0)

        # Sample longer than seq_len
        result = packer.add_sample([1, 2, 3, 4, 5, 6, 7, 8])

        # Should truncate to seq_len and emit
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [1, 2, 3, 4, 5])

        stats = packer.get_stats()
        self.assertGreater(stats['discard_ratio'], 0)

    def test_exact_fit_single_sample(self):
        """Test sample that exactly fits seq_len."""
        packer = SequencePacker(seq_len=5, eos_token_id=0)

        result = packer.add_sample([1, 2, 3, 4, 5])

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [1, 2, 3, 4, 5])

    def test_packing_efficiency_perfect(self):
        """Test packing efficiency with perfect packing."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        # Pack exactly 10 tokens
        packer.add_sample([1, 2, 3])
        packer.add_sample([4, 5])
        result = packer.add_sample([6, 7, 8])

        stats = packer.get_stats()
        self.assertEqual(stats['packing_efficiency'], 1.0)
        self.assertEqual(stats['discard_ratio'], 0.0)

    def test_packing_efficiency_with_padding(self):
        """Test packing efficiency with padding."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        packer.add_sample([1, 2, 3])
        packer.flush()

        stats = packer.get_stats()
        # 3 real tokens / 10 total = 0.3
        self.assertAlmostEqual(stats['packing_efficiency'], 0.3, places=2)

    def test_avg_samples_per_sequence(self):
        """Test average samples per sequence calculation."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        # First sequence: 3 samples
        packer.add_sample([1, 2, 3])
        packer.add_sample([4, 5])
        packer.add_sample([6, 7, 8])

        # Second sequence: 1 sample (flushed)
        packer.add_sample([9, 10, 11])
        packer.flush()

        stats = packer.get_stats()
        # 4 samples / 2 sequences = 2.0
        self.assertEqual(stats['avg_samples_per_sequence'], 2.0)

    def test_empty_sample(self):
        """Test that empty samples are ignored."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        result = packer.add_sample([])
        self.assertIsNone(result)

        packer.add_sample([1, 2, 3])
        packer.flush()

        stats = packer.get_stats()
        # Empty sample shouldn't affect stats
        self.assertEqual(stats['avg_samples_per_sequence'], 1.0)

    def test_multiple_sequences(self):
        """Test packing multiple sequences."""
        packer = SequencePacker(seq_len=6, eos_token_id=0)

        # Sequence 1: [1,2] + [0] + [3,4,5] = 6
        packer.add_sample([1, 2])
        result1 = packer.add_sample([3, 4, 5])
        self.assertEqual(result1, [1, 2, 0, 3, 4, 5])

        # Sequence 2: [6,7] + [0] + [8,9,10] = 6
        packer.add_sample([6, 7])
        result2 = packer.add_sample([8, 9, 10])
        self.assertEqual(result2, [6, 7, 0, 8, 9, 10])

        stats = packer.get_stats()
        self.assertEqual(stats['packing_efficiency'], 1.0)
        self.assertEqual(stats['avg_samples_per_sequence'], 2.0)

    def test_buffer_overflow_prevention(self):
        """Test that buffer never exceeds seq_len."""
        packer = SequencePacker(seq_len=5, eos_token_id=0)

        packer.add_sample([1, 2])
        result = packer.add_sample([3, 4, 5])

        # Should emit [1,2,0,0,0] and buffer [3,4,5]
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

        # Flush remaining
        result2 = packer.flush()
        self.assertEqual(len(result2), 5)

    def test_single_token_samples(self):
        """Test packing many single-token samples."""
        packer = SequencePacker(seq_len=5, eos_token_id=0)

        packer.add_sample([1])
        packer.add_sample([2])
        result = packer.add_sample([3])
        # [1] + [0] + [2] + [0] + [3] = 5

        self.assertIsNotNone(result)
        self.assertEqual(result, [1, 0, 2, 0, 3])


class TestPackerEdgeCases(unittest.TestCase):
    """Edge case tests."""

    def test_seq_len_one(self):
        """Test with seq_len=1."""
        packer = SequencePacker(seq_len=1, eos_token_id=0)

        result = packer.add_sample([5])
        self.assertEqual(result, [5])

        # Oversized sample
        result2 = packer.add_sample([1, 2, 3])
        self.assertEqual(result2, [1])

    def test_large_seq_len(self):
        """Test with large seq_len."""
        packer = SequencePacker(seq_len=1000, eos_token_id=0)

        for i in range(10):
            result = packer.add_sample([i] * 50)
            self.assertIsNone(result)

        result = packer.flush()
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 1000)

    def test_all_same_token(self):
        """Test packing samples with same token value."""
        packer = SequencePacker(seq_len=10, eos_token_id=0)

        packer.add_sample([1, 1, 1])
        packer.add_sample([1, 1])
        result = packer.add_sample([1, 1, 1])

        self.assertIsNotNone(result)
        # [1,1,1,0,1,1,0,1,1,1]
        self.assertEqual(len(result), 10)

    def test_consecutive_flush(self):
        """Test multiple consecutive flushes."""
        packer = SequencePacker(seq_len=5, eos_token_id=0)

        packer.add_sample([1, 2])
        packer.flush()

        result = packer.flush()
        self.assertIsNone(result)  # Second flush should return None


if __name__ == '__main__':
    unittest.main()
