import torch


def intervene(q, kv_heads):
    # Scalar heads, one decode step. K and V have shape [heads, time].
    if kv_heads not in (1, len(q)):
        raise ValueError("expected MQA or MHA")
    k = torch.tensor([[0.0, 1.0]]).repeat(kv_heads, 1)
    v = torch.tensor([[2.0, 4.0]]).repeat(kv_heads, 1)
    weights = (q[:, None] * k).softmax(-1)
    before = (weights * v).sum(-1)
    v[0, 1] += 10
    after = (weights * v).sum(-1)
    return before, after - before
