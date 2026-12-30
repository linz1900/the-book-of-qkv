import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def reliability(probs, labels, bins=10):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels)
    if bins < 1 or p.ndim != 2 or y.shape != (len(p),) or not len(p):
        raise ValueError("invalid dimensions")
    if not np.isin(y, np.arange(p.shape[1])).all():
        raise ValueError("unknown class")
    if not ((p >= 0) & (p <= 1)).all() or not np.allclose(p.sum(1), 1):
        raise ValueError("invalid probabilities")
    confidence = p.max(1)
    correct = p.argmax(1) == y
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for j in range(bins):
        select = index == j
        n = int(select.sum())
        if n:
            rows.append(
                (
                    n,
                    float(confidence[select].mean()),
                    float(correct[select].mean()),
                )
            )
        else:
            rows.append((0, None, None))
    return rows


def draw(rows):
    fig = Figure(figsize=(4.5, 4.1), layout="tight")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="0.65")
    for n, c, acc in rows:
        if n:
            ax.scatter(c, acc, color="#006d77")
            ax.annotate(
                f"n={n}",
                (c, acc),
                xytext=(-28, 6),
                textcoords="offset points",
            )
    ax.set(
        xlim=(0, 1.06),
        ylim=(-0.04, 1.09),
        aspect="equal",
        xlabel="Mean confidence",
        ylabel="Accuracy",
    )
    fig.canvas.draw()
    return fig
