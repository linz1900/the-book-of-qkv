import torch
for cls in torch.optim.SGD,torch.optim.AdamW:
    p=torch.nn.Parameter(torch.ones(2,dtype=torch.float64))
    opt=cls([p],lr=.1,weight_decay=0)
    for g in [[1.,10.],[-1.,10.]]:
        p.grad=p.new_tensor(g)
        opt.step()
        print(cls.__name__,p.tolist())
    assert abs(p[0].item()-(1 if cls==torch.optim.SGD else .90526316))<1e-6
