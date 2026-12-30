"""续写时保留每行的位置。Preserve the per-example RoPE offset across chunks."""
from __future__ import annotations
import math
import torch
from torch import Tensor


def rotate_chunk(q: Tensor, k: Tensor, valid: Tensor, offset: Tensor,
                 base: float = 10000., step: float = 1.) -> tuple[Tensor, Tensor, Tensor]:
    """Interleaved pairs. Call on new Q and K only. Leave cached keys untouched.
    每对相邻通道一组。offset 是每条样本已处理的有效 token 数，不含补齐位置。
    """
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("expected Q,K [batch,heads,time,width] with common time and width")
    b, _, t, d = q.shape
    if not d or d % 2 or not q.is_floating_point() or k.dtype != q.dtype:
        raise ValueError("expected a positive even floating point width")
    if valid.shape != (b,t) or valid.dtype != torch.bool:
        raise ValueError("expected boolean [batch,time] mask")
    if offset.shape != (b,) or offset.dtype != torch.long or (offset < 0).any():
        raise ValueError("expected nonnegative int64 offsets")
    if any(x.device != q.device for x in (k,offset,valid)):
        raise ValueError("use one device")
    if not math.isfinite(base) or base <= 1 or not math.isfinite(step) or step <= 0:
        raise ValueError("check rotation base and angle step")
    n = valid.long().sum(1)
    if (offset > 2**53 - n).any():
        raise ValueError("position exceeds float64 integer precision")
    pos = offset[:,None] + valid.long().cumsum(1) - 1
    pos = pos.masked_fill(~valid, 0)
    channels = torch.arange(0, d, 2, dtype=torch.float64, device=q.device)
    freq = step * base ** (-channels / d)
    angles = pos[:,None,:,None].double() * freq
    if not torch.isfinite(angles).all():
        raise FloatingPointError("rotation angles overflowed")
    c, s = angles.cos(), angles.sin()

    def rotate(x):
        a = x[..., 0::2].double()
        b = x[..., 1::2].double()
        y = torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2)
        return y.to(x.dtype).masked_fill(~valid[:,None,:,None], 0)

    return rotate(q), rotate(k), offset + n


if __name__ == "__main__":
    x = torch.tensor([1.,0.]).view(1,1,1,2).expand(1,1,4,2)
    valid = torch.ones(1,4,dtype=torch.bool)
    start = torch.zeros(1,dtype=torch.long)
    full, _, _ = rotate_chunk(x,x,valid,start,step=math.pi/2)
    wrong, _, _ = rotate_chunk(x[:,:,2:],x[:,:,2:],valid[:,2:],start,step=math.pi/2)
    assert wrong[0,0,0,0] == 1 and full[0,0,2,0] == -1
    torch.manual_seed(3)
    q, k = torch.randn(2,3,6,8), torch.randn(2,1,6,8)
    mask = torch.tensor([[0,0,1,1,1,1],[1,1,1,1,1,0]],dtype=torch.bool)
    for q,k,m in ((x,x,valid), (q,k,mask)):
        start = torch.zeros(len(q),dtype=torch.long)
        a,b,end = rotate_chunk(q,k,m,start,step=math.pi/2)
        for cut in range(1, q.size(2)):
            u,v,cursor = rotate_chunk(q[:,:,:cut],k[:,:,:cut],m[:,:cut],start,step=math.pi/2)
            cache = v.clone()
            r,s,done = rotate_chunk(q[:,:,cut:],k[:,:,cut:],m[:,cut:],cursor,step=math.pi/2)
            torch.testing.assert_close(a, torch.cat((u,r),dim=2))
            torch.testing.assert_close(b, torch.cat((v,s),dim=2))
            assert torch.equal(cursor, m[:,:cut].sum(1))
            assert torch.equal(cache,v) and torch.equal(end,done)
    print(full[0,0,:,0].round().tolist(), end.tolist())
