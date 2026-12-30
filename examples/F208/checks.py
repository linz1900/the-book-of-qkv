from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(4)
image = torch.tensor([1.0, 0.0, 0.0, 1.0])
order = torch.tensor([2, 0, 3, 1])
model = MaskedImage()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for step in range(80):
    pred, loss, _ = model(image, torch.randperm(4), 0.5)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
for ratio in (0.25, 0.5, 0.75):
    pred, loss, hidden = model(image, order, ratio)
    changed = image.clone()
    changed[hidden] += 9
    assert torch.equal(pred, model(changed, order, ratio)[0])
    assert torch.allclose(loss, (pred - image)[hidden].square().mean())
    assert hidden.tolist() == order[int(4 * (1 - ratio)) :].tolist()
    filled = image.clone()
    filled[hidden] = pred[hidden].detach()
    print(ratio, filled.view(2, 2), loss.item())
torch.testing.assert_close(
    model(image, order[[1, 0, 2, 3]], 0.5)[0], model(image, order, 0.5)[0]
)
