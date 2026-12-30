"""E98 · 文本读取图像 / Gated cross-attention between language layers."""
import math
import torch
from torch import nn


class CrossAdapter(nn.Module):
    """x [B,T,D], visual [B,P,V], valid [B,P] where True means usable."""
    def __init__(self, width, vision_dim, heads=1, gate=0.):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, vision_dim, heads)) or width % heads:
            raise ValueError("invalid widths or head count")
        self.attn = nn.MultiheadAttention(width, heads, bias=False,
                                          kdim=vision_dim, vdim=vision_dim,
                                          batch_first=True)
        self.gate = nn.Parameter(torch.tensor(float(gate)))

    def forward(self, x, visual, valid=None):
        if x.ndim != 3 or x.size(2) != self.attn.embed_dim:
            raise ValueError("text must be [B,T,D]")
        if (visual.ndim != 3 or visual.size(0) != x.size(0)
                or visual.size(-1) != self.attn.kdim):
            raise ValueError("visual must be [B,P,V]")
        if (x.device != self.gate.device or visual.device != x.device
                or x.dtype != self.gate.dtype or visual.dtype != x.dtype):
            raise ValueError("match module dtype and device")
        if valid is None:
            valid = torch.ones(visual.shape[:2], device=x.device, dtype=torch.bool)
        if (valid.shape != visual.shape[:2] or valid.dtype != torch.bool
                or valid.device != x.device):
            raise ValueError("expected boolean [B,P] validity")
        # 全空行不进入 softmax。Exclude empty rows before attention.
        rows = valid.any(dim=1).nonzero().flatten()
        if rows.numel() == 0:
            return x
        patches = visual[rows].masked_fill(~valid[rows, :, None], 0.)
        context, _ = self.attn(x[rows], patches, patches,
                               key_padding_mask=~valid[rows], need_weights=False)
        return x.index_add(0, rows, self.gate * context)


if __name__ == "__main__":
    block = CrossAdapter(1, 2)
    # 每个图块的两列分别给 K 和 V。Read keys and values separately.
    with torch.no_grad():
        block.attn.q_proj_weight.fill_(1.)
        block.attn.k_proj_weight.copy_(torch.tensor([[1., 0.]]))
        block.attn.v_proj_weight.copy_(torch.tensor([[0., 1.]]))
        block.attn.out_proj.weight.fill_(1.)
    text = torch.ones(2, 1, 1)
    visual = torch.tensor([[[0., 2.], [math.log(3.), 6.]]]*2)
    valid = torch.tensor([[True, True], [False, False]])
    assert torch.equal(block(text, visual, valid), text)
    with torch.no_grad():
        block.gate.fill_(0.2)
    out = block(text, visual, valid)
    torch.testing.assert_close(out.flatten(), torch.tensor([2., 1.]))
    torch.testing.assert_close(block(text, visual.flip(1), valid), out)
    out.sum().backward()
    assert abs(block.gate.grad.item()-5) < 1e-5
    assert torch.equal(block(text, visual[:, :0]), text)
    try:
        block(text, visual, valid[:, :1])
    except ValueError:
        print(out.detach().flatten().tolist())
    else:
        raise AssertionError("bad mask accepted")
