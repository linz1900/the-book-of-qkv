"""定位 batch/head 轴互换。Regression test for silent attention mask broadcasting."""
from __future__ import annotations
import math
import torch
from torch import Tensor


def attention(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> Tensor:
    """Causal self-attention. Here valid[b,t] marks both queries and keys."""
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("expected [batch,heads,time,width] tensors")
    b, _, t, d = q.shape
    if not d or not t or valid.shape != (b,t) or valid.dtype != torch.bool:
        raise ValueError("expected nonempty time and width and bool [batch,time]")
    for x in (q,k,v):
        if x.device != valid.device or not x.is_floating_point() or x.dtype != q.dtype:
            raise ValueError("use one device and one floating point dtype")
    input_dtype = q.dtype
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    present = valid[:, None, :, None]
    q, k, v = (x.masked_fill(~present, 0).to(dtype) for x in (q,k,v))
    logits = (q @ k.transpose(-1,-2)) / math.sqrt(d)
    causal = torch.ones(t, t, device=q.device, dtype=torch.bool).tril()
    # 显式留出头轴和查询轴。[B,1,1,K] cannot be confused with [1,H,1,K].
    keep = causal & valid[:,None,None,:] & present
    logits = logits.masked_fill(~keep, -torch.inf)
    if not torch.isfinite(logits.masked_select(keep)).all() or not torch.isfinite(v).all():
        raise FloatingPointError("invalid unmasked activations")
    # 全屏蔽行先置零，避免 softmax(-inf,...,-inf)。Zero weights again afterwards.
    safe = logits.masked_fill(~keep.any(-1, keepdim=True), 0.)
    weights = safe.softmax(-1).masked_fill(~keep, 0.)
    return (weights @ v).to(input_dtype)


if __name__ == "__main__":
    valid = torch.tensor([[False,True], [True,True]])
    v = torch.tensor([2.,6.]).view(1,1,2,1).expand(2,2,2,1)
    q = k = torch.zeros_like(v)
    # 只复现末行。The missing axis silently applies each sample's flags to a head.
    logits = q @ k.transpose(-1,-2)
    wrong = logits.masked_fill(~valid[:,None,:], -torch.inf).softmax(-1) @ v
    assert wrong[:,:,-1,0].tolist() == [[6.,4.],[6.,4.]]
    out = attention(q,k,v,valid)
    assert out[:,:,-1,0].tolist() == [[6.,6.],[4.,4.]]
    assert (out[0,:,0] == 0).all()
    future = torch.tensor([2.,6.,100.]).view(1,1,3,1).expand(1,3,3,1).clone()
    q = k = torch.zeros_like(future)
    valid = torch.ones(1,3,dtype=torch.bool)
    expected = attention(q,k,future,valid)
    future[:,:,2] *= -1
    actual = attention(q,k,future,valid)
    torch.testing.assert_close(expected[:,:,:2], actual[:,:,:2])
    assert actual[0,0,1,0] == 4
    pad = torch.full((1,1,1,1), float("nan"))
    assert attention(pad,pad,pad,torch.tensor([[False]])).item() == 0
    print(out[:,:,-1,0].tolist())
