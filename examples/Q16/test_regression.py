import torch
from solution import MultiHeadAttention

def test_packed_and_bounded():
    for seed in range(10):
        torch.manual_seed(seed)
        m=MultiHeadAttention(64,4,batch_first=True).eval()
        r=torch.nn.MultiheadAttention(64,4,batch_first=True).eval()
        layers=[m.q_proj,m.k_proj,m.v_proj]
        with torch.no_grad():
            r.in_proj_weight.copy_(torch.cat([l.weight for l in layers]))
            r.in_proj_bias.copy_(torch.cat([l.bias for l in layers]))
            r.out_proj.load_state_dict(m.out_proj.state_dict())
        x=torch.randn(2,8,64)*100
        actual,_=m(x,x,x)
        expected,_=r(x,x,x)
        torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-5)
        _, weights=m(x,x,x,attn_mask=torch.ones(8,8,dtype=torch.bool))
        assert torch.count_nonzero(weights)==0
