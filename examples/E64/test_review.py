from solution import TemperatureSampler
import torch, pytest
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_opposite_extremes(dtype):
    m=torch.finfo(dtype).max
    probs=TemperatureSampler(temperature=m).get_probabilities(torch.tensor([[m,-m]],dtype=dtype))
    torch.testing.assert_close(probs,torch.tensor([[1.,-1.]],dtype=dtype).softmax(-1))

@pytest.mark.parametrize('dtype', [torch.float16,torch.float32,torch.float64])
@pytest.mark.parametrize('temp', [1e8,1e308])
def test_rank_before_rounding(dtype,temp):
    raw = torch.tensor([[0.,1.],[1.,1.]],dtype=dtype)
    got = TemperatureSampler(temperature=temp,top_k=1).get_probabilities(raw)
    torch.testing.assert_close(got,torch.tensor([[0.,1.],[1.,0.]],dtype=dtype))


def test_nucleus_uses_raw_rank_after_probability_tie():
    x=torch.tensor([[0.,1.]],dtype=torch.float16)
    assert TemperatureSampler(temperature=1e308,top_p=.5).get_probabilities(x).tolist()==[[0.,1.]]
