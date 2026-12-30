from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

w = fit("abcdefgh" * 10 + "abbcdeffgh" * 3)
held = ids("abcdfegh" * 16 + "a")
assert len(held) - 1 == 128
print("FP32", evaluate((w,), held))
for fraction in (1.0, 0.8):
    packed, steps = pack(w, fraction)
    restored = unpack(packed, steps)
    direct = (w.view(-1, 4) / steps).round().clamp(-7, 7) * steps
    torch.testing.assert_close(restored, direct.view_as(w))
    stats = evaluate((packed, steps), held)
    assert stats["payload"] == 96 and stats["file"] > 96
    assert stats["ppl"] >= 1 and stats["batch_us"] > 0
    print(fraction, stats)
assert torch.equal(
    unpack(*pack(torch.zeros_like(w), 1.0)), torch.zeros_like(w)
)


class FakeTimer:
    def __init__(self, *args, **kwargs):
        pass

    def blocked_autorange(self, min_run_time):
        from types import SimpleNamespace

        return SimpleNamespace(median=0.003)


old_timer = Timer
Timer = FakeTimer
assert evaluate((w,), held)["batch_us"] == 3000
Timer = old_timer
