from solution import AdvancedMultiHeadAttention
import torch, pytest

def test_batch_broadcast_rejected():
    m = AdvancedMultiHeadAttention(12, 3, 6)
    q, kv = torch.zeros(1, 1, 12), torch.zeros(2, 4, 12)
    with pytest.raises(ValueError):
        m(q, kv, kv)
    assert m(q, kv[:1], kv[:1]).shape == q.shape
    assert m(q[0], kv[0], kv[0], return_attention=True)[1].shape == (3, 1, 4)
