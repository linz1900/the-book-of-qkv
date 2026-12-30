import torch


def shares(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


x = torch.arange(8).reshape(2, 4)
even, left = x[:, ::2], x[:, :2]
