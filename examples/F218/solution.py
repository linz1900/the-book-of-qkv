from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


def fit():
    torch.manual_seed(5)
    center = torch.tensor([1.0, 0.5])
    real = center + 0.65 * torch.randn(80, 2)
    fake = -center + 0.65 * torch.randn(80, 2)
    points = torch.cat([real, fake])
    labels = torch.cat([torch.ones(80), torch.zeros(80)])
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.3)
    for _ in range(100):
        logits = model(points).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, points, labels


def draw(model, points, labels, path=None):
    # Parametrize the boundary without dividing by its slope.
    w = model.weight[0].detach()
    if w.norm() == 0:
        raise ValueError("zero normal")
    base = -model.bias.item() * w / w.square().sum()
    tangent = torch.stack([-w[1], w[0]]) / w.norm()
    a, b = base - 12 * tangent, base + 12 * tangent
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 8 8">']
    svg.append('<rect x="-4" y="-4" width="8" height="8" fill="white"/>')
    for (x, y), real in zip(points.tolist(), labels.tolist()):
        c = "#1766ae" if real else "#ce6711"
        svg.append(f'<circle cx="{x}" cy="{-y}" r=".05" fill="{c}"/>')
    svg.append(
        f'<line x1="{a[0]}" y1="{-a[1]}" x2="{b[0]}" y2="{-b[1]}" '
        'stroke="black" stroke-width=".03" stroke-dasharray=".12 .07"/>'
    )
    image = "".join(svg) + "</svg>"
    if path is not None:
        Path(path).write_text(image, encoding="utf-8")
    return image
