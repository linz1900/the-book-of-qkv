"""Public tests for Q103"""
import pytest
import torch
import torch.nn as nn
from solution import CrossModalRetrieval, cross_modal_retrieval_loss

class SimpleEncoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.proj(x.mean(dim=1) if x.dim() == 3 else x)

class TestCrossModalRetrieval:
    def test_basic_retrieval(self):
        img_enc = SimpleEncoder(3, 256)
        txt_enc = SimpleEncoder(384, 256)
        retrieval = CrossModalRetrieval(img_enc, txt_enc)

        images = torch.randn(4, 3, 224, 224)  # Simplified as vectors
        texts = torch.randn(4, 20, 384)

        img_emb = retrieval.encode_images(images.mean(dim=(2, 3)))
        txt_emb = retrieval.encode_texts(texts)

        loss, metrics = retrieval.compute_retrieval_loss(img_emb, txt_emb)

        assert loss.numel() == 1
        assert img_emb.shape == txt_emb.shape == (4, 256)
        for batch in (img_emb, txt_emb):
            torch.testing.assert_close(batch.norm(dim=-1), torch.ones(4))
        assert 'i2t_loss' in metrics and 't2i_loss' in metrics
        assert loss.item() == pytest.approx((metrics["i2t_loss"] + metrics["t2i_loss"]) / 2)

    def test_retrieval_function(self):
        img_feats = torch.randn(8, 256, requires_grad=True)
        raw = img_feats
        txt_feats = torch.randn(8, 256, requires_grad=True)
        raw_text = txt_feats

        img_feats = torch.nn.functional.normalize(img_feats, dim=-1)
        txt_feats = torch.nn.functional.normalize(txt_feats, dim=-1)

        loss = cross_modal_retrieval_loss(img_feats, txt_feats)
        assert loss.requires_grad
        loss.backward()
        for original in (raw, raw_text):
            assert torch.isfinite(original.grad).all()
            assert torch.count_nonzero(original.grad) > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
