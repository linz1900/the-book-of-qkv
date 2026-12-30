import torch
torch.set_num_threads(1)
p = torch.nn.Parameter(torch.tensor(0.))
opt = torch.optim.SGD([p],lr=0.1,momentum=0.9)
schedule = torch.optim.lr_scheduler.StepLR(opt,1,gamma=.5)
scaler = torch.amp.GradScaler('cpu',init_scale=128.)
for overflow in (False, True):
    opt.zero_grad(set_to_none=True)
    for targets in ([1.],[4.]*9):
        loss=((p-torch.tensor(targets))**2).sum()/20
        scaler.scale(loss).backward()
    if overflow: p.grad.fill_(float('inf'))
    start=scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    if scaler.get_scale()>=start: schedule.step()
    print(overflow,p.item(),opt.state[p]['momentum_buffer'].item(),schedule.last_epoch,scaler.get_scale())
    assert abs(p.item()-.37)<1e-6 and schedule.last_epoch==1
assert scaler.get_scale()==64
