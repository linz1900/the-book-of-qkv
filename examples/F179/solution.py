import torch


def rotate(x, pos):
    a, b = x.unbind(-1)
    theta = torch.as_tensor(pos, dtype=x.dtype)
    c, s = theta.cos(), theta.sin()
    return torch.stack((a * c - b * s, a * s + b * c), -1)


def logits(x, down, up, pe, qc, qp, start=0):
    z = x @ down
    pos = torch.arange(len(x)) + start
    k_rot = rotate(x @ pe, pos)
    q_rot = rotate(qp, pos[-1])
    content = torch.einsum("hd,hrd->hr", qc, up) @ z.T
    scale = (qc.size(-1) + qp.size(-1)) ** -0.5
    return (content + q_rot @ k_rot.T) * scale, z, k_rot
