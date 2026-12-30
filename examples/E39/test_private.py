"""Private evaluation for Dynamic RoPE"""

import torch
import pytest
import threading
from solution import DynamicRoPE


class TestAdvancedExtension:
    def test_large_scale_extension(self):
        """Test extension to very large sequence lengths"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=512)

        rope.extend_to_length(65536)
        assert rope.get_current_max_length() == 65536

        batch, num_heads, seq_len, head_dim = 1, 4, 16, 64
        q = torch.randn(batch, num_heads, seq_len, head_dim)
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        position_ids = torch.randint(65000, 65016, (batch, seq_len))

        q_rot, k_rot = rope.apply_rope(q, k, position_ids)
        assert not torch.isnan(q_rot).any()

    def test_multiple_small_extensions(self):
        """Test many small incremental extensions"""
        rope = DynamicRoPE(head_dim=32, initial_max_seq_len=128)

        for target in [256, 512, 768, 1024, 2048, 4096]:
            rope.extend_to_length(target)
            assert rope.get_current_max_length() == target


class TestThreadSafety:
    def test_concurrent_extensions(self):
        """Test thread-safe concurrent extensions"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=100)

        def extend_task(target):
            rope.extend_to_length(target)

        threads = [
            threading.Thread(target=extend_task, args=(1000,)),
            threading.Thread(target=extend_task, args=(2000,)),
            threading.Thread(target=extend_task, args=(1500,)),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert rope.get_current_max_length() == 2000

    def test_concurrent_apply_and_extend(self):
        """Test concurrent apply_rope and extend operations"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=512)

        results = []

        def apply_task():
            batch, num_heads, seq_len, head_dim = 2, 4, 8, 64
            q = torch.randn(batch, num_heads, seq_len, head_dim)
            k = torch.randn(batch, num_heads, seq_len, head_dim)
            position_ids = torch.randint(1000, 1008, (batch, seq_len))
            q_rot, k_rot = rope.apply_rope(q, k, position_ids)
            results.append(not torch.isnan(q_rot).any())

        threads = [
            threading.Thread(target=apply_task),
            threading.Thread(target=apply_task),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(results)


class TestEfficiency:
    def test_incremental_computation(self):
        """Test that extension only computes new positions"""
        rope = DynamicRoPE(head_dim=64, initial_max_seq_len=1000)

        original_cache_size = rope.cos_cached.shape[0]
        rope.extend_to_length(2000)
        new_cache_size = rope.cos_cached.shape[0]

        assert new_cache_size == 2000
        assert new_cache_size - original_cache_size == 1000


class TestExtensionAccuracy:
    def test_extended_positions_accuracy(self):
        """Test that extended positions have correct frequencies"""
        rope1 = DynamicRoPE(head_dim=64, initial_max_seq_len=4096)
        rope2 = DynamicRoPE(head_dim=64, initial_max_seq_len=128)
        rope2.extend_to_length(4096)

        # Compare values at extended positions
        test_positions = torch.tensor([[2000, 2500, 3000, 3500]])
        cos1 = rope1.cos_cached[test_positions]
        cos2 = rope2.cos_cached[test_positions]

        assert torch.allclose(cos1, cos2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
