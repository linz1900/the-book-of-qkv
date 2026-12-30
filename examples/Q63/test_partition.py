import torch
import pytest
from solution import AudioAligner


def test_slot_partitions():
    with pytest.raises(ValueError):
        AudioAligner(1,1,1.5)
    for n in range(1,32):
        x = torch.arange(1.,n+1).reshape(1,n,1)
        valid = torch.ones(1,n,dtype=torch.bool)
        for k in range(1,n+1):
            m = AudioAligner(1,1,k)
            with torch.no_grad():
                m.proj.weight.fill_(1)
            y,counts = m(x,valid)
            windows = [x[0,i*n//k:(i+1)*n//k] for i in range(k)]
            assert counts[0].tolist() == [len(w) for w in windows]
            assert y.flatten().tolist() == [w.mean().item() for w in windows]
