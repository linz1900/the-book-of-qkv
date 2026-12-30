from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(35)
block = nn.TransformerEncoderLayer(
    4, 2, 8, dropout=0.0, batch_first=True, norm_first=True
).eval()
e = torch.randn(2, 5, 4)
plain, dp = follow(block, e, 3, False)
again, da = follow(block, e, 3, True)
assert torch.equal(plain[0], again[0])
assert not torch.allclose(plain[1], again[1])
with torch.no_grad():
    torch.testing.assert_close(plain[2], block(plain[1]))
    torch.testing.assert_close(again[2], block(again[1] + e))
    assert all(state.shape == e.shape for state in again)
    assert torch.equal(block(e), plain[0]) and not torch.equal(
        block(e), plain[1]
    )
print("RMS changes", dp, da)
