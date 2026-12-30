import torch


def feature(mode):
    with mode():
        return torch.ones(1, 2) * 3


head = torch.nn.Linear(2, 1, bias=False)
a = feature(torch.no_grad)
b = feature(torch.inference_mode)
