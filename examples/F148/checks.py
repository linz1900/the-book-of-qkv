from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import math

p = torch.tensor([[-2.0, -4.0]], requires_grad=True)
ref = torch.tensor([[-3.0, -4.0]], requires_grad=True)
loss, win = dpo(p, ref, 0.5)
assert abs(loss.item() - math.log1p(math.exp(-0.5))) < 1e-6
assert abs(win.item() - 1 / (1 + math.exp(-0.5))) < 1e-6
loss.backward()
assert ref.grad is None and p.grad[0, 0] < 0 < p.grad[0, 1]
assert dpo(p.flip(1), ref.flip(1), 0.5)[0] > loss
both_down = ref.detach() - torch.tensor([[1.0, 3.0]])
assert dpo(both_down, ref, 0.5)[0] < math.log(2)
print(loss.item(), win.item(), p.grad)
