import torch,pytest
from solution import ScaledDotProductAttention
@pytest.mark.parametrize("bias",[1e40,-1e40])
def test_overflow_on_conversion(bias):
    q=torch.zeros(1,1,1,1)
    k=torch.zeros(1,1,2,1)
    with pytest.raises(ValueError): ScaledDotProductAttention()(q,k,k,torch.tensor([0.,bias],dtype=torch.double))
def test_overflow_on_addition():
    q=torch.ones(1,1,1,1)
    with pytest.raises(ValueError): ScaledDotProductAttention()(q,2e38*q,q,2e38*q)
