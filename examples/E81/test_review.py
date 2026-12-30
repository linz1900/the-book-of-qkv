import torch
from solution import StreamingKVCache


def test_bounded_fifo_last_six_slots():
    s=StreamingKVCache(1,1,6,'fifo',1,2,torch.float32)
    x=torch.arange(10000.).reshape(1,1,-1,1)
    assert s.append(x,-x)==9994
    k,v=s.get_kv()
    assert k.flatten().tolist()==[0.,9995.,9996.,9997.,9998.,9999.]
    assert torch.equal(k,-v)
    assert s.total_evictions==9994
