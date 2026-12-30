import numpy as np
from matplotlib.figure import Figure


def evaluate(reader, lengths):
    rows = []
    for n in lengths:
        if n < 3 or n % 3:
            raise ValueError("need three equal groups")
        other = [(f"key{i}", str(i)) for i in range(n - 1)]
        hits = []
        for i in range(n):
            doc = other[:i] + [("amber", "731X")] + other[i:]
            hits.append(reader(doc, "amber") == "731X")
        rows.append(np.array(hits).reshape(3, -1).mean(1))
    return np.stack(rows)


def heatmap(rates, lengths):
    fig = Figure(figsize=(5, 3), layout="constrained")
    ax = fig.subplots()
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3), ["First", "Middle", "Last"])
    ax.set_yticks(range(len(lengths)), lengths)
    ax.set(xlabel="Target third", ylabel="Records", title="Exact match")
    for (i, j), r in np.ndenumerate(rates):
        ax.text(
            j,
            i,
            f"{r:.0%}",
            ha="center",
            va="center",
            color="white" if r > 0.5 else "black",
        )
    return fig
