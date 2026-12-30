import pytest
import torch
from solution import *

@pytest.mark.parametrize("mode", ["concat", "add", "gated", "aligned_concat"])
def test_distance_boundary_and_empty_queries(mode):
    model = AudioVisualFusion(2,3,8,2,mode)
    a,v = torch.randn(1,3,2), torch.randn(1,2,3)
    out, live = model(a,v,audio_times=[[0,20,200]],video_times=[[40,41]],
                      radius=20,return_mask=True)
    expected = [False,True,False] + ([True,False] if mode=="concat" else [])
    assert live.tolist()==[expected]
    assert not out[~live].count_nonzero()
    v[:,1] += 1000.
    other = model(a,v,audio_times=[[0,20,200]],video_times=[[40,41]],radius=20)
    torch.testing.assert_close(out,other)


@pytest.mark.parametrize("mode", ["concat", "add", "gated", "aligned_concat"])
def test_all_masked_and_mixed_length(mode):
    model = AudioVisualFusion(2,3,8,2,mode)
    a,v = torch.randn(2,3,2),torch.randn(2,4,3)
    v[1] = torch.nan
    v.requires_grad_()
    out, valid = model(a,v,video_mask=torch.tensor([[1,0,1,0],[0,0,0,0]]),
                       return_mask=True)
    assert not valid[1].any() and not out[1].count_nonzero()
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(v.grad).all()
    solo = model(a[:1],v[:1,::2])
    torch.testing.assert_close(out[0,valid[0]],solo[0],atol=1e-6,rtol=1e-5)


def test_timestamp_wrapper():
    out = audio_visual_fusion(torch.zeros(1,2,3),torch.ones(1,2,1),3,1,"gated",audio_times=[[0,1]],video_times=[[1,2]],radius=0)
    assert out.shape == (1,2,512)


def test_missing_timestamp_rejected():
    model = AudioVisualFusion(2,3,8,2)
    with pytest.raises(ValueError):
        model(torch.zeros(1,2,2),torch.zeros(1,2,3),radius=1)


def test_projection_is_only_used_for_concatenated_channels():
    a, v = torch.randn(1, 3, 2), torch.randn(1, 5, 3)
    for mode, length in [("concat", 8), ("aligned_concat", 3)]:
        model = AudioVisualFusion(2, 3, 8, 2, mode)
        output = model(a, v)
        assert output.shape == (1, length, 8)
        assert hasattr(model, "fusion_proj") == (mode == "aligned_concat")
        output.sum().backward()
        assert all(p.grad is not None for p in model.parameters())
