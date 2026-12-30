import torch, pytest
from solution import TransformerBlock

@pytest.mark.parametrize("strategy",["pre","post","sandwich"])
def test_empty_batch_mask_and_metrics(strategy):
    m=TransformerBlock(16,4,32, norm_strategy=strategy)
    e,empty=m(torch.empty(2,0,16))
    assert e.shape==(2,0,16) and len(empty)==7 and not any(empty.values())
    y,metrics=m(torch.randn(2,5,16),torch.ones(2,5,5))
    assert torch.isfinite(y).all() and 'attn_entropy' in metrics
    assert 0 <= metrics['attn_max_prob'] <= 1
