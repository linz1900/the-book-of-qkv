import math
import torch
import torch.nn.functional as F


def compare(scores, label):
    z = torch.tensor([scores], dtype=torch.float64)
    y = torch.tensor([label])
    shifted = z[0] - z.max()
    manual = math.log(sum(math.exp(a) for a in shifted.tolist()))
    manual -= shifted[label].item()
    correct = F.cross_entropy(z, y).item()
    twice = F.cross_entropy(z.softmax(dim=1), y).item()
    return manual, correct, twice
