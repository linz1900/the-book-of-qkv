import torch
g=torch.tensor(0.,requires_grad=True)
w=torch.tensor(1.)
loss=torch.nn.functional.softplus(-w*g)
loss.backward()
updated=g.detach()-.2*g.grad
probability=(w*updated).sigmoid()
print(g.grad.item(), updated.item(), probability.item())
assert g.grad==-.5 and abs(updated.item()-.1)<1e-7 and abs(probability.item()-.52497919)<1e-7
