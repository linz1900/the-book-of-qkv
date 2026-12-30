import pytest
from solution import compare_contexts


def test_fixed_extension_short_input_and_used_length():
    rows = compare_contexts(steps=3, repeats=1, fixed_target=16)
    assert len(rows) == 10
    assert all(r['target']==16 and r['tokens']==8 for r in rows)
    short = {r['method']:r['ppl'] for r in rows if r['length']==8}
    assert short['dynamic']==pytest.approx(short['none'])
    assert abs(short['linear']-short['none'])>1e-6
    with pytest.raises(ValueError):
        compare_contexts(fixed_target=0)


def test_reject_fractional_lengths_and_rank_zero():
    import torch
    from solution import apply_rope_with_scaling
    x=torch.ones(1,1,1,4)
    ids=torch.tensor([[1]])
    with pytest.raises(ValueError):
        apply_rope_with_scaling(x,x,ids,"linear",16.,8)
    with pytest.raises(ValueError):
        apply_rope_with_scaling(x.squeeze().sum(),x,ids,"linear",16,8)
