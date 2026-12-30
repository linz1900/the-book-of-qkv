import numpy as np
from itertools import groupby
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from sklearn.metrics import precision_recall_curve


def sweep(y, score):
    if len(y) != len(score) or not set(y) <= {0, 1} or not sum(y):
        raise ValueError("aligned binary labels with positives required")
    if not np.isfinite(score).all():
        raise ValueError("invalid score")
    ranked = sorted(zip(score, y), reverse=True)
    positives = sum(y)
    tp = fp = 0
    rows = []
    for threshold, group in groupby(ranked, key=lambda pair: pair[0]):
        for _, label in group:
            tp += label
            fp += 1 - label
        rows.append((threshold, tp, fp, tp / (tp + fp), tp / positives))
    return rows


def draw(rows):
    precision = [p for _, _, _, p, _ in reversed(rows)] + [1.0]
    recall = [r for _, _, _, _, r in reversed(rows)] + [0.0]
    fig = Figure(figsize=(5, 3.4), layout="tight")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.step(recall, precision, where="post", color="#006d77")
    ax.scatter(recall[:-1], precision[:-1], color="#006d77")
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.05),
        xlabel="Recall",
        ylabel="Precision",
    )
    fig.canvas.draw()
    return fig
