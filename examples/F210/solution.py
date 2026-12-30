import math
import torch
from torch import nn
import torch.nn.functional as F


def clip_loss(scores, scale=5.0):
    labels = torch.arange(len(scores))
    logits = scores * scale
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )


def fit(images, texts, steps=100):
    image_head = nn.Linear(images.size(1), 3, bias=False)
    text_head = nn.Linear(texts.size(1), 3, bias=False)
    params = list(image_head.parameters()) + list(text_head.parameters())
    opt = torch.optim.Adam(params, lr=0.04)

    def scores():
        x = F.normalize(image_head(images), dim=-1)
        y = F.normalize(text_head(texts), dim=-1)
        return x @ y.T

    before = scores().detach()
    for _ in range(steps):
        opt.zero_grad()
        clip_loss(scores()).backward()
        opt.step()
    return before, scores().detach()
