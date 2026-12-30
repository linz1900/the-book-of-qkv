from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

router, shared = nn.Linear(4, 4, bias=False), expert()
pool = nn.ModuleList(expert() for _ in range(4))
with torch.no_grad():
    router.weight.copy_(torch.eye(4))
x = torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
assert count(router, shared, pool) == 256
assert [active(x[:1], router, shared, pool, k) for k in (1, 2)] == [112, 160]
assert active(x, router, shared, pool, 1) == 160
assert active(x, router, shared, pool, 2) == 256
print(count(router, shared), count(*pool))
