"""Public tests for E108"""
import pytest
import torch
from solution import AudioVisualFusion

class TestAudioVisualFusion:
    def test_concat_fusion(self):
        fusion = AudioVisualFusion(128, 256, hidden_dim=512, fusion_mode="concat")
        audio = torch.randn(2, 10, 128)
        video = torch.randn(2, 8, 256)
        fused = fusion(audio, video)
        assert fused.shape == (2, 18, 512)

    def test_add_fusion(self):
        fusion = AudioVisualFusion(128, 256, hidden_dim=512, fusion_mode="add")
        audio = torch.randn(2, 10, 128)
        video = torch.randn(2, 8, 256)
        fused = fusion(audio, video)
        assert fused.shape == (2, 10, 512)

    def test_gated_fusion(self):
        fusion = AudioVisualFusion(128, 256, hidden_dim=512, fusion_mode="gated")
        audio = torch.randn(2, 10, 128)
        video = torch.randn(2, 8, 256)
        fused = fusion(audio, video)
        assert fused.shape == (2, 10, 512)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
