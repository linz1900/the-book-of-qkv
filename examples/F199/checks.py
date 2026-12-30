from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

image = torch.tensor([[0.0, 0.0, 3.0, 3.0]] * 3)
kernel = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]])
result = correlate(image, kernel)
ref = F.conv2d(image[None, None], kernel[None, None])
assert result.tolist() == [[0.0, 6.0, 0.0]] * 2
torch.testing.assert_close(result, ref[0, 0])
assert torch.equal(correlate(image + 10, kernel), result)
assert torch.equal(correlate(image, kernel.flip((0, 1))), -result)
print(result)
