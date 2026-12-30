import torch,pytest
from solution import apply_rotary_pos_emb as apply, precompute_freqs_cis as tables

def test_custom_positions():
    q, k = torch.randn(2, 1, 2, 4, 32, generator=torch.Generator().manual_seed(29))
    ids=torch.tensor([[5,6,7,8]])
    with pytest.raises(ValueError):
        apply(q,q,*tables(32,8),position_ids=ids)
    c,s=tables(32,int(ids.max())+1)
    ref_q, ref_k = apply(q, k, c[5:], s[5:])
    for cos, sin in [(c, s), (c[None, None], s[None, None])]:
        out_q, out_k = apply(q, k, cos, sin, position_ids=ids)
        assert out_q.shape == q.shape and out_k.shape == k.shape
        torch.testing.assert_close(out_q, ref_q)
        torch.testing.assert_close(out_k, ref_k)
    with pytest.raises(ValueError):
        apply(q,q,c,s,-ids)

