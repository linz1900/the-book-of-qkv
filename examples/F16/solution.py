import torch

x = torch.arange(6).reshape(2, 3)
bias = torch.tensor([[1, 2, 3]], dtype=torch.float32)
view = bias.expand(2, -1)
copy = bias.repeat(2, 1)
prediction = x + bias
