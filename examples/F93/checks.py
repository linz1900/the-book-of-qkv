from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(13)
alphabet = "|rainsow!"
net = TinyGPT(**cpu).eval()
ids = torch.tensor([encode("rain", alphabet)])
assert ids.tolist() == [[1, 2, 3, 4]]
scores = net(ids)
assert scores.shape == (1, 4, len(alphabet)) == (1, 4, 9)
x = net.token(ids) + net.pos.weight[:4]
hidden = net.norm(net.decoder(x))
assert hidden.shape == (1, 4, 16)
for j in range(9):
    expected = (hidden * net.token.weight[j]).sum(-1)
    torch.testing.assert_close(scores[..., j], expected, atol=2e-6, rtol=1e-5)
torch.testing.assert_close(net(ids[:, :2]), scores[:, :2])
for text in ("fog", "", "rainrain!"):
    try:
        net(torch.tensor([encode(text, alphabet)]))
    except ValueError:
        continue
    raise AssertionError(text)
print(ids, scores.shape)
