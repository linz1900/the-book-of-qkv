import pytest
import torch
from solution import PrefixCachingManager


def test_three_levels_and_failed_write():
    c = PrefixCachingManager(1, 1, 4)
    x = torch.arange(1., 5.).reshape(1, 1, 4, 1)
    c.append("a", x[:, :, :2], -x[:, :, :2])
    c.fork_sequence("a", "b")
    c.append("b", x[:, :, 2:3], -x[:, :, 2:3])
    c.fork_sequence("b", "c")
    c.append("c", x[:, :, 3:], -x[:, :, 3:])
    nodes = list(c.seq_to_node.values())
    assert [n.ref_count for n in nodes] == [3, 2, 1]
    c.delete_sequence("b")
    c.delete_sequence("a")
    assert [n.ref_count for n in nodes] == [1, 1, 1]
    y = x[:, :, :1] * 9
    with pytest.raises(ValueError):
        c.append("d", y, -y)
    torch.testing.assert_close(c.get_kv("c"), (x, -x))
    assert c.total_tokens_stored == 4 and "d" not in c.seq_to_node
    c.delete_sequence("c")
    assert not c.roots and c.total_tokens_stored == 0
    c.append("d", y, -y)


def test_equal_keys_are_insufficient():
    x = torch.tensor([1., 2.]).view(1, 1, 2, 1)
    altered = x.clone()
    altered[:, :, 0] = 2
    for v, common in [(x, 2), (altered, 0)]:
        c = PrefixCachingManager(1, 1, 4)
        c.append(1, x, x)
        c.append(2, x, v)
        assert c.find_common_prefix([1, 2]) == common
        assert c.total_tokens_stored == 4
