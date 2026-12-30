from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

data = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])
z = encode(data)
assert z.tolist() == [3.0, -3.0]
assert torch.equal(decode(z), data)
draws = torch.randn(1000, generator=torch.Generator().manual_seed(5))
generated = decode(draws)
assert nearest_error(generated, data).mean().item() > 0.05
assert nearest_error(decode(torch.zeros(1)), data).item() == 0.25
print(decode(z)[0], generated[0], nearest_error(generated, data).mean())
assert nearest_error(data, data).eq(0).all()
