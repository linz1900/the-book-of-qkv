import torch


def quantize(w, step=0.1):
    return (w / step).round().clamp(-7, 7) * step


def compensate(w, x, damping=0.1):
    if damping <= 0:
        raise ValueError("use positive damping")
    h = x.T @ x + damping * torch.eye(
        x.shape[1], device=x.device, dtype=x.dtype
    )
    u = torch.linalg.cholesky(torch.linalg.inv(h), upper=True)
    work, q, history = w.clone(), torch.empty_like(w), []
    for j in range(w.shape[1]):
        q[:, j] = quantize(work[:, j])
        error = (work[:, j] - q[:, j]) / u[j, j]
        work[:, j + 1 :] -= error[:, None] * u[j, j + 1 :]
        work[:, j] = q[:, j]
        history.append(work.clone())
    return q, history
