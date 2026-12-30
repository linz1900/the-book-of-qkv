"""Public test cases for E87"""
import pytest
import torch
import torch.nn.functional as F
from solution import vision_language_alignment_loss, VisionLanguageAlignmentLoss

class TestAlignmentLoss:
    def test_basic_loss_computation(self):
        B, d, T, V = 4, 256, 20, 1000
        vision_emb = F.normalize(torch.randn(B, d), dim=-1)
        text_emb = F.normalize(torch.randn(B, d), dim=-1)
        caption_logits = torch.randn(B, T, V)
        caption_labels = torch.randint(0, V, (B, T))
        caption_mask = torch.ones(B, T)

        loss, loss_dict = vision_language_alignment_loss(
            vision_emb, text_emb, caption_logits, caption_labels, caption_mask
        )

        assert loss.numel() == 1
        assert 'contrastive_loss' in loss_dict
        assert 'caption_loss' in loss_dict
        scores = vision_emb @ text_emb.T / 0.07
        labels = torch.arange(B)
        contrast = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
        caption = F.cross_entropy(caption_logits.flatten(0, 1), caption_labels.flatten())
        assert loss_dict["contrastive_loss"] == pytest.approx(contrast.item())
        assert loss_dict["caption_loss"] == pytest.approx(caption.item())
        torch.testing.assert_close(loss, contrast + caption)

    def test_module_wrapper(self):
        loss_fn = VisionLanguageAlignmentLoss()
        B = 2
        vision_emb = F.normalize(torch.randn(B, 128), dim=-1)
        text_emb = F.normalize(torch.randn(B, 128), dim=-1)
        caption_logits = torch.randn(B, 10, 500, requires_grad=True)
        caption_labels = torch.randint(0, 500, (B, 10))
        caption_mask = torch.ones(B, 10)

        loss, _ = loss_fn(vision_emb, text_emb, caption_logits, caption_labels, caption_mask)
        assert loss.requires_grad
        loss.backward()
        assert torch.isfinite(caption_logits.grad).all()
        expected = caption_logits.detach().softmax(-1) - F.one_hot(caption_labels, 500)
        torch.testing.assert_close(caption_logits.grad, expected / caption_labels.numel())

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
