from torch import nn


def count(specs):
    pairs = nn.ModuleList()
    expected = 0
    for din, dout, r in specs:
        if min(din, dout, r) <= 0:
            raise ValueError("positive dimensions required")
        expected += r * (din + dout)
        pairs.append(
            nn.Sequential(
                nn.Linear(din, r, bias=False), nn.Linear(r, dout, bias=False)
            )
        )
    actual = sum(p.numel() for p in pairs.parameters() if p.requires_grad)
    return expected, actual
