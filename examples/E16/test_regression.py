import torch
from solution import create_causal_mask, create_causal_mask_v2, apply_attention_mask

def test_two_padding_conventions():
    pad=torch.tensor([[False,False,True]])
    for fn in (create_causal_mask,create_causal_mask_v2):
        mask=fn(3,pad,dtype=torch.float32)
        assert mask.dtype==torch.float32
        assert mask[0,0,2].tolist()==[0,0,1]
        assert fn(3,pad,block_queries=True)[0,0,2].all()
        assert torch.isneginf(apply_attention_mask(torch.zeros_like(mask).half(),mask)[0,0,2,2])


def test_contiguous_independent_storage():
    """Flat writes must not leak across batches, calls, or input tensors."""
    for fn in (create_causal_mask, create_causal_mask_v2):
        for flags in ([False] * 4, [False, True, False, True]):
            pad = torch.tensor([flags]).expand(3, -1)
            original = pad.clone()
            for dtype in (torch.bool, torch.uint8, torch.float32):
                for both in (False, True):
                    first = fn(4, pad, dtype=dtype, block_queries=both)
                    second = fn(4, pad, dtype=dtype, block_queries=both)
                    expected = first.clone()
                    assert first.shape == (3, 1, 4, 4)
                    assert first.is_contiguous() and first.dtype == dtype
                    flat = first.view(-1)
                    flat[0] = 1
                    assert first[0, 0, 0, 0] == 1
                    assert torch.equal(first[1:], expected[1:])
                    assert torch.equal(second, expected)
                    assert torch.equal(pad, original)


def test_mask_against_scalar_rule():
    """Enumerate every length-four padding pattern, including holes and left padding."""
    import itertools
    flags = list(itertools.product([False, True], repeat=4))
    pad = torch.tensor(flags).repeat_interleave(2, dim=1)[:, ::2]
    assert not pad.is_contiguous()
    for fn in (create_causal_mask, create_causal_mask_v2):
        for both in (False, True):
            expected = torch.tensor([
                [[j > i or row[j] or (both and row[i]) for j in range(4)]
                 for i in range(4)]
                for row in flags
            ])
            actual = fn(4, pad, block_queries=both)
            assert torch.equal(actual[:, 0], expected)
            assert torch.equal(actual.view(16, 16), expected.flatten(1))


def test_no_padding_table_and_in_place_input_changes():
    for fn in (create_causal_mask, create_causal_mask_v2):
        pad = torch.zeros((2, 3), dtype=torch.bool)
        before = fn(3, pad)
        pad[0, 0] = True
        after = fn(3, pad)
        assert not before[0, 0, 0, 0] and after[0, 0, 0, 0]
        assert torch.equal(before[1], after[1])
        assert fn(3).shape == (1, 1, 3, 3)
        assert torch.equal(before[0], fn(3)[0])
