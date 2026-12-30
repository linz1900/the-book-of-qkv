import torch


def fake4(w):
    step = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7
    return (w / step).round().clamp(-7, 7) * step


def search(x, w):
    target = x @ w.T
    importance = x.abs().mean(dim=0).clamp_min(1e-6)
    trials = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = importance**alpha
        scaled = w * s
        torch.testing.assert_close((x / s) @ scaled.T, target)
        restored = fake4(scaled) / s
        mse = ((x @ restored.T - target) ** 2).mean().item()
        trials.append((alpha, mse, restored))
    return min(trials, key=lambda trial: trial[1]), trials
