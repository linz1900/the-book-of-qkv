import torch
from torch.utils.data import Dataset, DataLoader


class Windows(Dataset):
    def __init__(self, docs, width):
        if width < 1:
            raise ValueError("width must be positive")
        self.docs = [torch.tensor(d, dtype=torch.long) for d in docs]
        self.width = width
        self.starts = [
            (i, s)
            for i, d in enumerate(self.docs)
            for s in range(0, len(d) - width, width)
        ]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        i, s = self.starts[index]
        window = self.docs[i][s : s + self.width + 1]
        return window[:-1], window[1:]
