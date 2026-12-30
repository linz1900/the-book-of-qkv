from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))


class Zero(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


torch.manual_seed(11)
block = Block(4, 2)
x = torch.randn(2, 3, 4, requires_grad=True)
u = x + block.attn(block.norm1(x))
torch.testing.assert_close(block(x), u + block.ff(block.norm2(u)))
ff = block.ff
block.ff = Zero()
torch.testing.assert_close(block(x), u)
block.ff = ff
block.attn = Zero()
torch.testing.assert_close(block(x), x + ff(block.norm2(x)))
block.ff = Zero()
assert torch.equal(block(x), x)
dy = torch.randn_like(x)
block(x).backward(dy)
assert torch.equal(x.grad, dy)
print(x.grad.shape)
