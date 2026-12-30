import pytest
import torch
from solution import CompressedKVCache


def test_only_new_chunk_is_pruned_and_a_rejected_append_is_replayable():
    c = CompressedKVCache(1,1,4)
    q = torch.zeros(1,1,1,1)
    c.append(q,q+9)
    x = q.expand(1,1,2,1)
    kw = dict(threshold=.5, keep_recent=1)
    before = c.get_compression_stats()
    attempt = c.append_incremental(x,x,q,**kw,max_error=1.)
    assert not attempt["committed"] and attempt["max_abs_error"] == pytest.approx(1.5)
    assert c.get_compression_stats() == before
    assert c.get_kv()[1].item() == 9
    retry = c.append_incremental(x,x,q,**kw,max_error=1.5)
    assert retry["committed"] and retry["dropped"] == 1
    assert c.get_kv()[1].flatten().tolist() == [9.,0.]
    assert c.compute_attention(q).item() == 4.5
    assert c.append_incremental(x,x,q,**kw,max_error=1.)["committed"]
    assert c.get_kv()[1].flatten().tolist() == [9.,0.,0.]


def test_reject_too_large_or_invalid_chunk():
    c = CompressedKVCache(1,1,2)
    q = torch.zeros(1,1,1,1)
    c.append(q,q)
    for x, limit in [(q, -1.), (q.expand(1,1,2,1), 1.)]:
        with pytest.raises(ValueError):
            c.append_incremental(x,x,q,threshold=0.,keep_recent=0,max_error=limit)
        assert c.current_size == 1
