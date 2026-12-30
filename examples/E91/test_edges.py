import torch
from torch.nn.functional import cross_entropy
from solution import collate


def test_ignored_patches_receive_next_token_gradient():
    t = torch.tensor
    x, y, keep = collate([(t([4, -1, 8]), t([-100, -100, 8]), [t([91, 92, 93])])])
    assert x.tolist() == [[4, 91, 92, 93, 8]]
    assert y.tolist() == [[-100, -100, -100, -100, 8]] and keep.all()
    emb = torch.zeros(1, 5, requires_grad=True)
    score = (emb * keep).cumsum(1)
    logits = torch.stack((torch.zeros_like(score), score), dim=-1)
    target = y[:, 1:].clone()
    target[target == 8] = 1
    loss = cross_entropy(logits[:, :-1].reshape(-1, 2), target.flatten())
    loss.backward()
    assert emb.grad.tolist() == [[-.5, -.5, -.5, -.5, 0.]]
