import torch,pytest
from solution import TemperatureSampler

def test_top_p_nucleus_filtering():
    x=torch.tensor([[10.,5.,3.,1.,.1],[2.,2.,2.,1.,.5]])
    p=TemperatureSampler(top_p=.9).get_probabilities(x)
    orig=x.softmax(-1)
    keep=p>0
    mass=(orig*keep).sum(-1)
    smallest=orig.masked_fill(~keep,torch.inf).amin(-1)
    assert (mass >= .9).all() and ((mass - smallest) < .9).all()
    assert (orig.masked_fill(keep, -torch.inf).amax(-1) <= smallest).all()
    torch.testing.assert_close(p,orig*keep/mass[:,None])

def test_extreme_temperature():
    x=torch.tensor([[1.,2.,3.,10.]])
    low = TemperatureSampler(temperature=0.01, seed=42)
    assert low.sample(x).tolist() == [3]
    p = TemperatureSampler(temperature=10., seed=42).get_probabilities(x)
    torch.testing.assert_close(p,(x/10).softmax(-1))
    assert p.std()<x.softmax(-1).std()

