"""E100 · 固定长度重采样 / Iterative Perceiver-style latent readout."""
import math
import torch
from torch import nn


class Resampler(nn.Module):
    """Inputs are [P_i,vision_dim] per example. Return [B,M,D] and presence."""
    def __init__(self, vision_dim, width, slots, rounds=2):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (vision_dim, width, slots, rounds)):
            raise ValueError("all sizes and rounds must be positive")
        self.rounds = rounds
        self.latents = nn.Parameter(torch.randn(slots, width)*.02)
        self.key = nn.Linear(vision_dim, width, bias=False)
        self.value = nn.Linear(vision_dim, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)

    def forward(self, rows):
        if not rows or any(x.ndim != 2 or x.size(-1) != self.key.in_features
                           for x in rows):
            raise ValueError("supply a nonempty batch of patch matrices")
        lengths = torch.tensor([len(x) for x in rows], device=self.latents.device)
        present = lengths > 0
        state = self.latents[None].expand(len(rows), -1, -1)
        ids = present.nonzero().flatten()
        if ids.numel() == 0:
            return state, present
        # 空样本保留初始值。Leave absent images at their initial latents.
        padded = nn.utils.rnn.pad_sequence(rows, batch_first=True)[ids]
        positions = torch.arange(padded.size(1), device=padded.device)
        blocked = positions[None, :] >= lengths[ids, None]
        k, v = self.key(padded), self.value(padded)
        h = state[ids]
        for _ in range(self.rounds):
            score = self.query(h) @ k.transpose(1, 2)
            score = score.float()/math.sqrt(h.size(-1))
            score = score.masked_fill(blocked[:, None, :], -torch.inf)
            h = h + score.softmax(-1).to(v.dtype) @ v
        return state.index_copy(0, ids, h), present


if __name__ == "__main__":
    m = Resampler(1, 1, slots=2)
    with torch.no_grad():
        m.latents[:, 0] = torch.tensor([0., -1.])
        for projection in (m.query, m.key, m.value):
            projection.weight.fill_(1.)
    x = torch.tensor([[0.], [2.]])
    out, present = m([x, x.repeat(2, 1), x[:0]])
    assert out.shape == (3, 2, 1)
    assert present.tolist() == [True, True, False]
    assert abs(out[0, 0, 0].item()-2.761594) < 1e-6
    torch.testing.assert_close(out[0], out[1])
    torch.testing.assert_close(out[2], m.latents)
    assert not m([x[:0]])[1].any()
    out[present].sum().backward()
    assert torch.isfinite(m.latents.grad).all()
    try:
        m([torch.zeros(4, 3)])
    except ValueError:
        print(out[0].detach().flatten().tolist())
    else:
        raise AssertionError("wrong width accepted")
