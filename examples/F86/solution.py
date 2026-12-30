import math
import torch
from torch import nn


def glu(x):
    if x.size(-1) % 2:
        raise ValueError("content and gate need equal widths")
    content, gate = x.chunk(2, dim=-1)
    return content * torch.sigmoid(gate)
