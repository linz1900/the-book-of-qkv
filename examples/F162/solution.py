import torch
from torch import nn
from torch.nn.functional import mse_loss


def train_critic(critic, states, old_value, advantage):
    target = (old_value + advantage).detach()
    predict = critic(states).squeeze(-1)
    if predict.shape != target.shape:
        raise ValueError("avoid target broadcasting")
    loss = mse_loss(predict, target)
    optimizer = torch.optim.SGD(critic.parameters(), lr=0.5)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        after = mse_loss(critic(states).squeeze(-1), target)
    return target, loss.item(), after.item()
