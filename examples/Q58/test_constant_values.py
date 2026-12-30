import torch
from solution import QueryReader


def test_constant_patch_value_with_repeated_queries():
    m = QueryReader(1,1,2)
    with torch.no_grad():
        m.query.fill_(1.)
        m.value.weight.fill_(1.)
        m.key.weight.fill_(1.)
    for n in (4,9):
        y,_ = m(torch.full((1,n,1),7.),torch.ones(1,n,dtype=torch.bool))
        torch.testing.assert_close(y,torch.full((1,2,1),7.))
