from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

features = {
    "dog": [1.0, 2.0],
    "cat": [2.0, 1.0],
    "a photo of a dog": [4.0, 0.0],
    "a photo of a cat": [0.0, 3.0],
}


def lookup(prompt):
    return torch.tensor(features[prompt])


image = torch.tensor([1.0, 0.0])
labels = ["dog", "cat"]
a = zero_shot(image, labels, ["{}"], lookup)
b = zero_shot(image, labels, ["a photo of a {}"], lookup)
assert a[0] == "cat" and b[0] == "dog"
assert torch.equal(b[1], torch.tensor([1.0, 0.0]))
print(a, b)
both = zero_shot(image, labels, ["{}", "a photo of a {}"], lookup)
s = 5**0.5
expected = (
    torch.tensor([1 + 1 / s, 2 / s])
    / ((1 + 1 / s) ** 2 + (2 / s) ** 2) ** 0.5
)
torch.testing.assert_close(both[1], expected)
