from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(12)
net = Decoder(4, 2, 2)
a, b = net.blocks
assert all(f"blocks.{i}.attn.qkv.weight" in net.state_dict() for i in (0, 1))
assert len(list(net.parameters())) == 2 * len(list(a.parameters()))
assert {p.data_ptr() for p in a.parameters()}.isdisjoint(
    p.data_ptr() for p in b.parameters()
)
x = torch.randn(1, 3, 4)
before = net(x).detach()
torch.testing.assert_close(before, b(a(x)))
snap = [p.detach().clone() for p in b.parameters()]
fixed = b(x).detach()
with torch.no_grad():
    a.attn.out.weight[0, 0] += 3
assert all(torch.equal(p, old) for p, old in zip(b.parameters(), snap))
torch.testing.assert_close(b(x), fixed)
assert not torch.allclose(net(x), before)
shared = nn.ModuleList([a] * 2)
assert shared[0].attn.out.weight is shared[1].attn.out.weight
print(len(list(net.parameters())), len(list(shared.parameters())))
