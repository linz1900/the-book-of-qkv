import torch
from solution import train


def test_growth_requires_consecutive_successes():
    x = torch.ones(1,1)
    m = torch.nn.Linear(1,1)
    opt = torch.optim.SGD(m.parameters(),lr=.01)
    for loss_only in (False, True):
        scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=2)
        # Squaring a residual of 1e20 overflows FP32 even with finite gradients.
        bad = (x, x*1e20) if loss_only else (x,x)
        log = train(m,[(x,x),bad,(x,x),(x,x)],opt,scaler,
                    inject=None if loss_only else {1:float('inf')})
        assert log == [(0,True,8.,8.),(1,False,8.,4.),
                       (2,True,4.,4.),(3,True,4.,8.)]
