import torch


def token_loss(logits, counts):
    c = logits.new_tensor(counts)
    if c.shape != logits.shape or (c < 0).any() or c.sum() == 0:
        raise ValueError("invalid token counts")
    return -(logits.log_softmax(0) * c).sum() / c.sum()


def adapt(train_counts, steps=8):
    scores = torch.tensor([0.8, -0.8], requires_grad=True)

    def evaluate():
        return [
            token_loss(scores.detach(), c).item() for c in ([9, 1], [2, 8])
        ]

    before = evaluate()
    for _ in range(steps):
        (grad,) = torch.autograd.grad(
            token_loss(scores, train_counts), scores
        )
        with torch.no_grad():
            scores -= 0.4 * grad
    return before, evaluate()
