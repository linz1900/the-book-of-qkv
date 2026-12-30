import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def objective(r, a, eps=0.2):
    return torch.minimum(r * a, r.clamp(1 - eps, 1 + eps) * a)


def curves():
    x = torch.linspace(0.4, 1.6, 121)
    fig = Figure(figsize=(6, 3.5), layout="tight")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for a in (1, -1):
        ax.plot(x, objective(x, a), label=f"A = {a:+d}")
    for boundary in (0.8, 1.2):
        ax.axvline(boundary, color="0.55", linestyle=":")
    ax.set(xlabel="New / old probability", ylabel="PPO objective")
    ax.legend()
    return fig
