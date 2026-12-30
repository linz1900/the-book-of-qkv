import pytest
import torch
from solution import PrefixCachingManager, TokenPrefixCache, CacheNode


def kv(*xs):
    x = torch.tensor(xs,dtype=torch.float32).view(1,1,-1,1)
    return x,-x


def test_no_tree_read_on_fork(monkeypatch):
    m = PrefixCachingManager(1,1,100)
    for i in range(100):
        m.append("a", *kv(i))
    old = CacheNode.__getattribute__
    def check(self, attr):
        assert attr not in ('parent','children','ref_count')
        return old(self, attr)
    with monkeypatch.context() as patch:
        patch.setattr(CacheNode, '__getattribute__', check)
        m.fork_sequence('a','b')
    assert m.get_sharing_statistics()['shared_nodes'] == 100
    m.delete_sequence('a')
    assert m.get_sharing_statistics()['shared_nodes'] == 0
    m.delete_sequence('b')
    assert not m.roots


def test_protected_paths():
    c = TokenPrefixCache(4)
    assert c.register("a",[1,2,3], *kv(1,2,3)) == 0
    assert c.register("b",[1,2,4], *kv(1,2,4)) == 2
    assert len(c.nodes) == 4
    k,v = kv(1,2)
    with pytest.raises(ValueError):
        c.register("c",[1,2], k, v+1)
    c.release("a")
    with pytest.raises(ValueError):
        c.register("d",[8,9], *kv(8,9))
    assert c.lookup([1,2,3])[0] == 3
    assert c.register("e",[9], *kv(9)) == 0
    assert c.lookup([1,2,3])[0] == 2
    n,k,v = c.lookup([1,2,4])
    assert n == 3
    torch.testing.assert_close((k,v), kv(1,2,4))
    v.zero_()
    assert c.lookup([1,2,4])[2].sum() == -7


def test_reuse_heavy_leaf_and_recursive_pruning():
    c = TokenPrefixCache(3)
    for i, x in enumerate([1,1,2,3,4]):
        c.register(i,[x],*kv(x))
        c.release(i)
    assert c.lookup([1])[0] == 1 and c.lookup([2])[0] == 0
    c.register("w",[3,4,5], *kv(3,4,5))
    c.release("w")
    c.register("x",[9,8,7], *kv(9,8,7))
    assert c.lookup([3]) == (0,None,None)
    assert c.lookup([9,8,7])[0] == 3


def test_protect_matched_path_while_extending():
    c = TokenPrefixCache(2)
    c.register("a",[2],*kv(2))
    c.release("a")
    c.register("b",[1],*kv(1))
    c.release("b")
    assert c.register("c",[2,3],*kv(2,3)) == 1
    assert c.lookup([2,3])[0] == 2
    assert c.lookup([1])[0] == 0
