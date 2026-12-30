"""E89 · 图块投影与位置编码 / Patch embedding with learned positions."""
import torch
from torch import nn
from torch.nn import functional as F


class PatchEmbedding(nn.Module):
    """Input [B,C,H,W]. Output [B,(H/P)*(W/P),D] in row-major order."""
    def __init__(self, channels, patch, hidden, max_patches):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (channels, patch, hidden, max_patches)):
            raise ValueError("all dimensions must be positive")
        self.channels, self.patch = channels, patch
        self.project = nn.Linear(channels * patch**2, hidden)
        self.position = nn.Embedding(max_patches, hidden)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != self.channels:
            raise ValueError("expected [B,C,H,W] with matching channels")
        h, w = image.shape[-2:]
        p = self.patch
        if min(h, w) == 0 or h % p or w % p:
            raise ValueError("both image sides must be positive multiples of P")
        n = (h // p) * (w // p)
        if n > self.position.num_embeddings:
            raise ValueError("position capacity exceeded")
        # 每列一个图块。Each column is one non-overlapping patch.
        patches = F.unfold(image, kernel_size=p, stride=p).transpose(1, 2)
        ids = torch.arange(n, device=image.device)
        return self.project(patches) + self.position(ids)[None, :, :]


if __name__ == "__main__":
    m = PatchEmbedding(1, 2, 1, 2)
    with torch.no_grad():
        m.project.weight.copy_(torch.tensor([[1., 0., 0., -1.]]))
        m.project.bias.zero_()
        m.position.weight[:, 0] = torch.tensor([0., 2.])
    x = torch.arange(1., 9.).reshape(1, 1, 2, 4)
    y = m(x)
    assert y.shape == (1, 2, 1)
    torch.testing.assert_close(y.flatten(), torch.tensor([-5., -3.]))
    y.sum().backward()
    assert m.position.weight.grad.eq(1).all()
    color = PatchEmbedding(3, 2, 8, 6)
    assert color(torch.ones(2, 3, 4, 6)).shape == (2, 6, 8)
    for bad in (torch.zeros(1, 1, 2, 3), torch.zeros(1, 1, 4, 4)):
        try:
            m(bad)
        except ValueError:
            continue
        raise AssertionError("bad image accepted")
    print(y.flatten().tolist())
