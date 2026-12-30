import torch
from torch import nn
from torch.nn.functional import cross_entropy


class WordModel(nn.Module):
    def __init__(self, initial, tied):
        super().__init__()
        vocab, width = initial.shape
        self.lookup = nn.Embedding.from_pretrained(
            initial.clone(), freeze=False
        )
        self.head = nn.Linear(width, vocab, bias=False)
        if tied:
            self.head.weight = self.lookup.weight
        else:
            self.head.weight = nn.Parameter(initial.clone())

    def forward(self, ids):
        return self.head(self.lookup(ids))


def count(model):
    return sum(p.numel() for p in model.parameters())
