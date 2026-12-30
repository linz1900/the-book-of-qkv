import torch
from torch.utils.data import Dataset, DataLoader


class Indexed(Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return index, self.values[index]


def epoch(shuffle, drop, seed=17):
    data = Indexed(torch.arange(10).square())
    loader = DataLoader(
        data,
        batch_size=4,
        shuffle=shuffle,
        drop_last=drop,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    return [(ids.tolist(), values.tolist()) for ids, values in loader]
