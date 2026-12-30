from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rng = torch.Generator().manual_seed(16)
x = torch.randn(1024, 12, generator=rng, dtype=torch.float64)
y = 2 * x[:, 0] + torch.randn(1024, generator=rng, dtype=x.dtype)
full = -2 * x.T @ y / len(y)
print("CPU threads", torch.get_num_threads())
noise = []
for size in [8, 64]:
    grads, seconds, rate = benchmark(x, y, size)
    assert rate == len(y) / seconds[1]
    assert len(grads) * size == len(y)
    torch.testing.assert_close(grads.mean(0), full)
    assert 0 < seconds[0] <= seconds[1] <= seconds[2] and rate > 0
    noise.append(grads[:, 0].std(unbiased=False).item())
    print(
        "batch, std, seconds (min/median/max), samples/s",
        size,
        noise[-1],
        seconds,
        round(rate),
    )
assert noise[1] <= noise[0]  # nested equal-size groups on this data
