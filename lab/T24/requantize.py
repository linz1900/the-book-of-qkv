"""Repeat the rank-2 comparison and isolate one extra quantization after merging."""
import torch, ast
from pathlib import Path
torch.set_num_threads(1)
rng=torch.Generator().manual_seed(42)
def draw(*s): return torch.randn(*s,generator=rng)
w=.1*draw(16,32)
delta=draw(16,2)@draw(2,32)
x=draw(80,32)
y=x@(w+.01*delta).T
a=(.05*draw(2,32)).requires_grad_()
b=torch.zeros(16,2,requires_grad=True)
tree=ast.parse((Path(__file__).resolve().parents[2]/'python/F139/solution.py').read_text())
table=torch.tensor(next(ast.literal_eval(n) for n in ast.walk(tree) if isinstance(n,ast.List) and len(n.elts)==16))
def quantize(t):
    s=t.abs().amax(dim=1,keepdim=True).clamp_min(1e-9)
    i=(t.unsqueeze(-1)/s.unsqueeze(-1)-table).abs().argmin(-1)
    return s*table[i]
base=quantize(w)
def pred(x): return x@base.T+(x@a.T)@b.T
opt=torch.optim.Adam([a,b],lr=.01)
for _ in range(12):
    opt.zero_grad(set_to_none=True)
    (pred(x[:64])-y[:64]).square().mean().backward()
    opt.step()
with torch.no_grad():
    ref=pred(x[64:])
    merged=base+b@a
    for name,z in [('unmerged',ref),('merged',x[64:]@merged.T),('requantized',x[64:]@quantize(merged).T),('twice',x[64:]@(merged+b@a).T)]:
        print(name,'target MSE',float((z-y[64:]).square().mean()),'max error wrt unmerged',float((z-ref).abs().max()))
    torch.testing.assert_close(ref,x[64:]@merged.T)
