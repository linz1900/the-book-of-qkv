import torch
from solution import mirostat_sampling


def test_unattainable_zero_bit_target():
    scores = torch.full((2, 100), -torch.inf)
    scores[0, :2] = 0
    scores[1, 2] = 0
    ids, history = mirostat_sampling(scores, 1., 3, learning_rate=10., eos_token_id=-1)
    assert history.tolist() == [[0., -10., -20.], [0., 0., 0.]]
    assert ids[0].unique().numel() == 1 and ids[0, 0].item() in [0, 1]
    assert ids[1].tolist() == [2, 2, 2]
