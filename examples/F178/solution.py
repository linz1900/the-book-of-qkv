import torch


def compare(x, down, uk, uv, query):
    z = x @ down  # [time, rank]
    keys, values = z @ uk, z @ uv  # [heads, time, width]
    scale = query.size(-1) ** -0.5
    scores = (keys * query[:, None]).sum(-1) * scale
    full = (scores.softmax(-1)[:, None] @ values).squeeze(1)

    q_low = torch.einsum("hd,hrd->hr", query, uk)
    weights = (q_low @ z.T * scale).softmax(-1)
    latent = torch.einsum("hr,hrd->hd", weights @ z, uv)
    return full, latent, (keys.nbytes + values.nbytes, z.nbytes)
