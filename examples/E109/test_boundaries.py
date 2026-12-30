import pytest
import torch
from solution import *

def test_right_padding_never_reaches_real_frames():
    model = TemporalVideoEncoder(8).eval()
    short = torch.randn(1,5,3,16,16)
    long = torch.randn(1,9,3,16,16)
    padded = torch.cat([short,torch.full((1,4,3,16,16),torch.nan)],1)
    out,valid = model(torch.cat([padded, long]),[5,9],return_mask=True)
    assert valid.tolist() == [[True,True,False],[True,True,True]]
    torch.testing.assert_close(out[0,:2],model(short)[0], atol=2e-6,rtol=1e-5)
    assert torch.count_nonzero(out[0,2:]) == 0


def test_temporal_positions_are_distinct():
    model = TemporalVideoEncoder(8).eval()
    with torch.no_grad():
        for p in model.conv3d.parameters():
            p.zero_()
    inputs = []
    model.temporal_attn.register_forward_pre_hook(lambda m,a: inputs.append(a[0]))
    model(torch.zeros(1,8,3,8,8))
    assert not torch.equal(inputs[0][0,0],inputs[0][0,1])


def test_invalid_lengths():
    model = TemporalVideoEncoder(8)
    with pytest.raises(ValueError):
        model(torch.zeros(1,5,3,8,8),[6])


def test_order_sensitivity_with_identical_frames_as_a_set():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(4101)
        model = TemporalVideoEncoder(16).eval()
        clip = torch.arange(9).float().reshape(1, 9, 1, 1, 1).expand(1, 9, 3, 16, 16)
        reversed_clip = clip.flip(1)
        torch.testing.assert_close(clip.mean(1), reversed_clip.mean(1))
        forward = model(clip)
        backward = model(reversed_clip)
        assert forward.shape == backward.shape == (1, 3, 16)
        assert (forward - backward).abs().max() > 1e-5
