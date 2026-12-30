from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

net = nn.ModuleList(
    [
        nn.ModuleDict(
            {k: nn.Linear(5, 3) for k in ("q_proj", "k_proj", "v_proj")}
        )
        for _ in range(2)
    ]
)
names = [f"{i}.{k}_proj" for i in range(2) for k in ("q", "v")]
x = torch.ones(1, 5)
old = net[1].q_proj(x).detach()
selected = attach(net, names)
print(sorted(selected))
assert selected == {n + suffix for n in names for suffix in (".A", ".B")}
assert torch.equal(net[1].q_proj(x), old)
assert all(isinstance(layer.k_proj, nn.Linear) for layer in net)
try:
    attach(net, ["0.qkv"])
except ValueError:
    pass
else:
    raise AssertionError("missing target accepted")
