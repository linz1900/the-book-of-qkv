import torch,math,pytest
from solution import alibi_attention
def test_ratio():
    q=torch.zeros(1,8,3,2)
    for mode,e in [('signed',1),('distance',-1)]:
        _,a=alibi_attention(q,q,q,return_scores=True,mode=mode)
        assert (a[0,0,2,0]/a[0,0,2,2]).item()==pytest.approx(math.exp(e))
