"""Private evaluation for Q97"""
import pytest
import torch
import torch.nn.functional as F
from solution import vision_language_alignment_loss

class TestAlignmentLossPrivate:
    def test_perfect_alignment(self):
        """Test loss when vision and text are identical."""
        B, d = 4, 128
        embeddings = F.normalize(torch.randn(B, d), dim=-1)
        caption_logits = torch.randn(B, 10, 500)
        caption_labels = torch.randint(0, 500, (B, 10))
        caption_mask = torch.ones(B, 10)

        loss, loss_dict = vision_language_alignment_loss(
            embeddings, embeddings, caption_logits, caption_labels, caption_mask
        )

        # Contrastive should be near zero for perfect alignment
        assert loss_dict['contrastive_loss'] < 1.0

    def test_gradient_flow(self):
        """Test gradients flow through both objectives."""
        B = 4
        vision_emb = F.normalize(torch.randn(B, 128, requires_grad=True), dim=-1)
        text_emb = F.normalize(torch.randn(B, 128, requires_grad=True), dim=-1)
        caption_logits = torch.randn(B, 10, 500, requires_grad=True)
        caption_labels = torch.randint(0, 500, (B, 10))
        caption_mask = torch.ones(B, 10)

        loss, _ = vision_language_alignment_loss(
            vision_emb, text_emb, caption_logits, caption_labels, caption_mask
        )
        vision_emb.retain_grad()
        text_emb.retain_grad()
        loss.backward()

        assert vision_emb.grad is not None
        assert text_emb.grad is not None
        assert caption_logits.grad is not None
        for tensor in (vision_emb, text_emb, caption_logits):
            assert torch.isfinite(tensor.grad).all()
            assert torch.count_nonzero(tensor.grad) > 0

    def test_masked_positions(self):
        """Test caption mask correctly zeros out positions."""
        B = 2
        vision_emb = F.normalize(torch.randn(B, 128), dim=-1)
        text_emb = F.normalize(torch.randn(B, 128), dim=-1)
        caption_logits = torch.randn(B, 10, 500)
        caption_labels = torch.randint(0, 500, (B, 10))

        # Mask half positions
        caption_mask = torch.zeros(B, 10)
        caption_mask[:, :5] = 1

        loss, loss_dict = vision_language_alignment_loss(
            vision_emb, text_emb, caption_logits, caption_labels, caption_mask
        )

        # Should still compute valid loss
        assert not torch.isnan(loss)
        assert loss.item() > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
