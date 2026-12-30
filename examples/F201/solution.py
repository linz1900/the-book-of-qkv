import torch
import torch.nn.functional as F


def pool(x):
    kwargs = dict(kernel_size=3, stride=1, padding=1)
    return (
        F.max_pool2d(x, **kwargs),
        F.avg_pool2d(x, **kwargs),
        F.avg_pool2d(x, count_include_pad=False, **kwargs),
    )
