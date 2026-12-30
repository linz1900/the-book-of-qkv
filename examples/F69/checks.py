from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

rnn = nn.RNN(1, 1, bias=False)
with torch.no_grad():
    rnn.weight_ih_l0.fill_(1.0)
    rnn.weight_hh_l0.fill_(0.5)
x = torch.tensor([1.0, 0.0, -1.0])
h = scan(x)
reverse = scan(x.flip(0))
ref, last = rnn(x[:, None])
torch.testing.assert_close(h, ref[:, 0])
assert h[-1] < 0 < reverse[-1]
assert h[-1] != scan(x[[1, 0, 2]])[-1]
_, carry = rnn(x[:2, None])
_, split_last = rnn(x[2:, None], carry)
torch.testing.assert_close(last, split_last)
assert last.item() != rnn(x[2:, None])[1].item()
print(h, reverse)
