import torch,pytest
from solution import PagedKVCache
def test_no_half_allocated_append():
    m=PagedKVCache(2,2,1,2,device="cpu")
    m.add_sequence(0)
    x=torch.zeros(5,1,2)
    with pytest.raises(RuntimeError):
        m.append_tokens(0,x,x)
    assert len(m.free_pages)==2 and m.sequences[0].page_ids==[]
    with pytest.raises(ValueError):
        m.append_tokens(0,x[:2],x[:1])
    assert len(m.free_pages)==2

def test_capacity_failure_preserves_unused_slot():
    cache=PagedKVCache(2,2,1,1,device='cpu')
    cache.add_sequence(4)
    items=torch.arange(1.,6.).reshape(5,1,1)
    cache.append_tokens(4,items[:3],-items[:3])
    saved=[a.clone() for a in (cache.key_pages,cache.value_pages)]
    with pytest.raises(RuntimeError):
        cache.append_tokens(4,items[3:],-items[3:])
    assert torch.equal(cache.key_pages,saved[0])
    assert torch.equal(cache.value_pages,saved[1])
