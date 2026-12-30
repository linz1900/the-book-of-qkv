from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

block = Down(3, 8).eval()
x = torch.randn(2, 3, 5, 7)
assert block.main(x).shape == block.skip(x).shape == (2, 8, 3, 4)
with torch.no_grad():
    block.main[-1].weight.zero_()
    block.main[-1].bias.zero_()
    assert torch.equal(block(x), block.skip(x).relu())
print(block(x).shape)
