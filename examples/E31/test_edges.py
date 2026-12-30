import math
import torch
from solution import RoPEWithScaling


def test_dynamic_scale_returns_to_window():
    def fresh():
        return RoPEWithScaling(4, 8, scaling_strategy="dynamic", scaling_factor=4)

    rope = fresh()
    for n, angle in [(8, 6), (9, 16/3), (12, 4), (8, 6)]:
        x = torch.zeros(1, 1, n, 4)
        x[..., 0] = 1
        y = rope.apply_rotary_pos_emb(x)
        want = torch.tensor([math.cos(angle), 0, math.sin(angle), 0])
        torch.testing.assert_close(y[0, 0, 6], want)
        torch.testing.assert_close(y, fresh().apply_rotary_pos_emb(x), rtol=0, atol=0)
