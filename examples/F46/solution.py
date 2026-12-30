import torch


def adam_trace(start, gradients, lr=0.01, betas=(0.9, 0.99), eps=1e-8):
    w = start.detach().clone()
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    b1, b2 = betas
    history = []
    for t, g in enumerate(gradients, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g.square()
        m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
        w = w - lr * m_hat / (v_hat.sqrt() + eps)
        history.append((w, m, v))
    return history
