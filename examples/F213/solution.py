import torch


def unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("invalid feature direction")
    return x / norm


def zero_shot(image, labels, templates, encode):
    if not labels or not templates:
        raise ValueError("empty label or template list")
    rows = []
    for name in labels:
        prompts = [template.format(name) for template in templates]
        embeddings = torch.stack([encode(t) for t in prompts])
        rows.append(unit(unit(embeddings).mean(0)))
    scores = unit(image) @ torch.stack(rows).T
    return labels[scores.argmax().item()], scores
