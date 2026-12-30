import torch


def slot(t, index):
    if len(index) != t.ndim:
        raise IndexError("wrong rank")
    start = t.storage_offset()
    for i, n, step in zip(index, t.shape, t.stride()):
        if type(i) is not int or not 0 <= i < n:
            raise IndexError(i)
        start += i * step
    return start


buf = torch.arange(24)
x = buf.view(2, 3, 4)[:, 1:].transpose(1, 2)
