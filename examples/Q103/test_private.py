"""Private evaluation for Q103"""
import pytest
import torch
import torch.nn as nn
from solution import CrossModalRetrieval

class SimpleEncoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)
    def forward(self, x):
        return self.proj(x.mean(dim=1) if x.dim() > 2 else x)

class TestCrossModalPrivate:
    def test_hard_negative_mining(self):
        """Verify hard negatives are selected correctly."""
        img_enc = SimpleEncoder(256, 128)
        txt_enc = SimpleEncoder(256, 128)
        retrieval = CrossModalRetrieval(img_enc, txt_enc, num_hard_negatives=2)

        img_feats = torch.randn(8, 256)
        txt_feats = torch.randn(8, 256)

        img_emb = torch.nn.functional.normalize(retrieval.encode_images(img_feats), dim=-1)
        txt_emb = torch.nn.functional.normalize(retrieval.encode_texts(txt_feats), dim=-1)

        similarity = retrieval.compute_similarity(img_emb, txt_emb)
        hard_mask = retrieval.mine_hard_negatives(similarity, torch.arange(8))

        # Should have exactly num_hard_negatives per row
        assert hard_mask.sum(dim=1).unique().item() == 2

    def test_retrieval_top_k(self):
        """Test top-k retrieval."""
        img_enc = SimpleEncoder(256, 128)
        txt_enc = SimpleEncoder(256, 128)
        retrieval = CrossModalRetrieval(img_enc, txt_enc)

        queries = torch.nn.functional.normalize(torch.randn(5, 128), dim=-1)
        candidates = torch.nn.functional.normalize(torch.randn(20, 128), dim=-1)

        indices, scores = retrieval.retrieve(queries, candidates, top_k=3)

        assert indices.shape == (5, 3)
        assert scores.shape == (5, 3)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
