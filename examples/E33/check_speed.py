"""Benchmark the original CPU workload, also verify gradients against explicit rotations."""
import torch, time
from solution import FixedRoPE
torch.manual_seed(33)
torch.set_num_threads(1)
for dtype in [torch.float32,torch.float64]:
    rope = FixedRoPE(64).to(dtype)
    p = torch.tensor([[3,0,4],[2,1,0]])
    a = torch.randn(2,3,4,64,dtype=dtype,requires_grad=True)
    # Strided tensors exercise the explicit real formula.
    b = torch.stack([a.detach(),a.detach()],dim=-1)[...,0].requires_grad_(True)
    for ids in (None,p):
        v = torch.randn_like(a)
        fast,slow = rope(a,ids),rope(b,ids)
        da,db = torch.autograd.grad([fast,slow],[a,b],[v,v])
        torch.testing.assert_close(fast,slow)
        torch.testing.assert_close(da,db)
        print(dtype, 'custom positions' if ids is not None else 'sequential', 'max abs forward',float((fast-slow).detach().abs().max()),'backward',float((da-db).abs().max()))
x = torch.randn(4,512,8,64)
model=FixedRoPE(dim=64)
for trial in range(5):
    y=model(x)
    start=time.perf_counter()
    for _ in range(10):
        y=model(x)
    print('Trial',trial+1,'ms per forward',100*(time.perf_counter()-start))

