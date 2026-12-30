"""Private evaluation for E108"""
import pytest
import torch
from solution import AudioVisualFusion

class TestAudioVisualPrivate:
    def test_gradient_flow(self):
        fusion = AudioVisualFusion(128, 256, hidden_dim=512)
        audio = torch.randn(2, 10, 128, requires_grad=True)
        video = torch.randn(2, 8, 256, requires_grad=True)
        fused = fusion(audio, video)
        fused.sum().backward()
        assert audio.grad is not None
        assert video.grad is not None

    def test_with_masking(self):
        fusion = AudioVisualFusion(128, 256, hidden_dim=512)
        audio = torch.randn(2, 10, 128)
        video = torch.randn(2, 8, 256)
        audio_mask = torch.ones(2, 10)
        video_mask = torch.ones(2, 8)
        video_mask[1, 4:] = 0  # Mask some video frames
        fused = fusion(audio, video, audio_mask, video_mask)
        assert not torch.isnan(fused).any()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
