import torch, pytest
from solution import apply_rotary_pos_emb, precompute_freqs_cis

@pytest.mark.parametrize("width", [0, 2, 4])
def test_queries_and_keys_must_correspond_before_broadcast(width):
    q = torch.ones(2, 2, 3, 4)
    cos, sin = precompute_freqs_cis(width or 4, 3)
    ids = torch.tensor([[0,1,2],[2,1,0]])
    for invalid in [q[:1], q[:, :1], q.double(), q[0]]:
        with pytest.raises(ValueError):
            apply_rotary_pos_emb(q, invalid, cos, sin, ids, width)
    qout, kout = apply_rotary_pos_emb(q, q, cos, sin, ids, width)
    torch.testing.assert_close(qout, kout)
    assert qout.shape == q.shape
