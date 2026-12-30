"""Private evaluation for E102"""
import pytest
import torch
from solution import MultimodalTokenBudgetAllocator

class TestTokenBudgetPrivate:
    def test_exact_budget_constraint(self):
        """Verify exact budget is met or slightly under."""
        modality_dims = {'img': 512, 'txt': 256, 'aud': 128}
        allocator = MultimodalTokenBudgetAllocator(modality_dims, total_budget=300, min_tokens_per_modality=20)

        features = {
            'img': torch.randn(1, 200, 512),
            'txt': torch.randn(1, 150, 256),
            'aud': torch.randn(1, 100, 128)
        }

        resampled = allocator(features)
        total = sum(f.shape[1] for f in resampled.values())
        assert total <= 300
        assert total >= 300 - 10  # Allow small slack

    def test_gradient_flow(self):
        """Ensure gradients flow through importance scoring."""
        modality_dims = {'img': 256}
        allocator = MultimodalTokenBudgetAllocator(modality_dims, total_budget=128, min_tokens_per_modality=32)

        features = {'img': torch.randn(1, 64, 256, requires_grad=True)}
        resampled = allocator(features)
        resampled['img'].sum().backward()

        assert features['img'].grad is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
