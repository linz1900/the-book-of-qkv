from solution import GuardedSGD
import torch
def test_parameter_name_is_not_a_stage():
    net=torch.nn.Linear(1,1)
    net.register_parameter("gradient_aux",torch.nn.Parameter(torch.tensor(float("nan"))))
    opt=GuardedSGD(net,lr=.01)
    row=opt.step(torch.ones(1,1),torch.ones(1,1),torch.nn.functional.mse_loss)
    assert not row['updated'] and row['failed']=='parameter/gradient_aux' and opt.scale==128
