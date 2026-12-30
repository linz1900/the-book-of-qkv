import torch
import pytest
from solution import CompressedKVCache


def test_mismatched_calibration_cannot_commit_or_change_cache():
    c = CompressedKVCache(1,1,20,torch.float32)
    x=torch.zeros(1,1,20,1)
    c.append(x,x)
    q=x[:,:,:1]
    for bad in (q.expand(2,1,1,1),q.expand(1,2,1,1),q.expand(1,1,1,2),
                q[:,:,:0],q.double(),q.to('meta')):
        with pytest.raises(ValueError):
            c.auto_compress(2,1.01,bad)
        assert c.current_size==20
        with pytest.raises(ValueError):
            c.measure_quality(bad,bad)
    for ratio,maximum in [(float('nan'),0.),(2.,float('inf'))]:
        with pytest.raises(ValueError):
            c.auto_compress(ratio,maximum,q)
    assert c.get_compression_stats()['payload_bytes']==160


def test_payload_and_worst_error_by_head():
    c=CompressedKVCache(2,1,20,torch.float32)
    k=torch.zeros(1,2,20,1)
    v=torch.zeros_like(k)
    v[:,0,:10]=2
    q=k[:,:,:1]
    c.append(k,v)
    assert c.get_compression_stats()['payload_bytes']==320
    assert c.auto_compress(2,0,q)['params'] is None
    torch.testing.assert_close(c.get_kv()[1],v)
    assert c.auto_compress(2,1.01,q)['best_ratio']==2
    stats=c.get_compression_stats()
    assert stats['payload_bytes']==160
    assert stats['max_abs_per_head']==pytest.approx([1,0])
    assert stats['quality_rmse']==pytest.approx(2**-.5)


def test_opposite_queries_after_manual_pruning():
    c=CompressedKVCache(1,1,2,torch.float32)
    k=torch.tensor([-1.,1.]).view(1,1,2,1)
    v=1-k
    q=-10*k
    c.append(k,v,'prune',keep_recent=1,importance_threshold=1.)
    assert c.get_kv()[0].item()==1
    ref=torch.nn.functional.scaled_dot_product_attention(q,k,v)
    assert ref.flatten().tolist()==pytest.approx([4.122307e-9,2])
    assert c.compute_attention(q).count_nonzero()==0
