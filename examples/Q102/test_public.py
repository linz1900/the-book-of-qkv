"""Public tests for Q102"""
import pytest
import torch
from solution import MultimodalTokenBudgetAllocator

class TestTokenBudgetAllocation:
    def test_basic_allocation(self):
        modality_dims = {'image': 512, 'text': 256}
        allocator = MultimodalTokenBudgetAllocator(modality_dims, total_budget=256, min_tokens_per_modality=32)

        features = {
            'image': torch.randn(2, 196, 512),
            'text': torch.randn(2, 128, 256)
        }

        resampled = allocator(features)

        # Check budget constraint
        total_tokens = sum(f.shape[1] for f in resampled.values())
        assert total_tokens <= 256

    def test_missing_modality(self):
        modality_dims = {'image': 512, 'audio': 256}
        allocator = MultimodalTokenBudgetAllocator(modality_dims, total_budget=200, min_tokens_per_modality=32)

        # Only provide image
        features = {'image': torch.randn(1, 100, 512)}

        resampled = allocator(features)
        assert 'image' in resampled
        assert resampled['image'].shape[1] <= 200

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
