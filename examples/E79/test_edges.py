import pytest
import torch
from solution import QuantizedKVCache


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_odd_rows_keep_separate_nibbles_and_scales(dtype):
    c = QuantizedKVCache(1, 8, 65, 2)
    x = torch.zeros(1, 8, 2, 65, dtype=dtype)
    x[:, :, 0] = 7
    x[:, :, 0, -1] = -7
    packed, scale = c.quantize_int4(x, "per_token")
    assert packed[0, 0].tolist() == [[255] * 32 + [129], [136] * 33]
    assert (scale == 1).all()
    assert torch.equal(c.dequantize_int4(packed, scale, 65), x)
    x[:, :, 0, -1] = -700
    packed, scale = c.quantize_int4(x, "per_token")
    y = c.dequantize_int4(packed, scale, 65)
    assert not y[..., :64].any() and (y[:, :, 0, -1] == -700).all()
    c.append(0, x, -x, "int4", "per_channel")
    assert torch.equal(c.get_kv(0)[0], x)
    assert c.memory_saved_ratio() == pytest.approx(1 - (66 + 130) / 260)
    split = QuantizedKVCache(1, 8, 65, 2)
    for part in x.split(1, dim=2):
        split.append(0, part, -part, "int4", "per_channel")
    assert split.memory_saved_ratio() == pytest.approx(1 - (66 + 260) / 260)


def test_blocked_row_does_not_add_opposite_infinities():
    c = QuantizedKVCache(1, 1, 2, 1, dtype=torch.float32)
    x = torch.full((1, 1, 1, 2), 1e20)
    c.append(0, x, torch.ones_like(x), "int8")
    mask = torch.full((1, 1), -torch.inf)
    assert not c.compute_attention(0, x, mask).any()
    for visible in [None, torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1)]:
        with pytest.raises(ValueError, match="visible score"):
            c.compute_attention(0, x, visible)
