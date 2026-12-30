import torch


from pathlib import Path


def sweep(fn, points):
    x = torch.tensor(points, dtype=torch.float64, requires_grad=True)
    y = fn(x)
    (slope,) = torch.autograd.grad(y.sum(), x)
    return y.detach(), slope


def draw():
    xs = [n / 20 for n in range(-80, 81)]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" ' 'viewBox="0 0 480 265">',
        '<rect width="480" height="265" fill="white"/>',
        '<path d="M40 115H440 M240 15V215" stroke="#888"/>',
    ]
    plots = [
        ("sigmoid", "#006987"),
        ("slope S", "#147b3c"),
        ("tanh", "#a1335e"),
        ("slope T", "#5435b8"),
    ]
    curves = sweep(torch.sigmoid, xs) + sweep(torch.tanh, xs)
    for i, ((label, color), curve) in enumerate(zip(plots, curves)):
        points = " ".join(
            f"{240+50*x},{115-100*y:.3f}" for x, y in zip(xs, curve.tolist())
        )
        lines.append(
            f'<polyline fill="none" stroke="{color}" '
            f'stroke-width="2" points="{points}"/>'
        )
        lines.append(
            f'<text x="{35+113*i}" y="252" ' f'fill="{color}">{label}</text>'
        )
    for x, y, text in [
        (30, 129, "-4"),
        (225, 130, "0"),
        (443, 129, "4"),
        (223, 15, "1"),
        (219, 218, "-1"),
    ]:
        lines.append(f'<text x="{x}" y="{y}">{text}</text>')
    return "".join(lines) + "</svg>"


chart = draw()
# To save, use Path("activations.svg").write_text(chart, encoding="utf-8")
xs = [-4, -2, 0, 2, 4]
s, ds = sweep(torch.sigmoid, xs)
t, dt = sweep(torch.tanh, xs)
print(torch.stack([s, ds, t, dt], dim=1))
