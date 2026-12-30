import torch
from solution import FlashAttentionCompat, AttentionBackend
def test_mask_intersection_and_no_future_leak():
    q=torch.zeros(1,1,4,4)
    v=torch.eye(4)[None,None]
    mask=torch.zeros(4,4)
    mask[:,1]=-torch.inf
    expected=torch.tensor([[1.,0,0,0],[1.,0,0,0],[.5,0,.5,0],[1/3,0,1/3,1/3]])
    for backend in (AttentionBackend.PYTORCH_SDPA,AttentionBackend.STANDARD):
        att=FlashAttentionCompat(dropout=0,force_backend=backend).eval()
        out,info=att(q,q,v,attn_mask=mask,is_causal=True)
        assert info['backend']==backend
        torch.testing.assert_close(out[0,0],expected)

def test_force_flash_on_cpu_exercises_sdpa_fallback():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compat = FlashAttentionCompat(force_backend=AttentionBackend.FLASH_ATTENTION).eval()
    q = torch.randn(1, 1, 3, 4)
    output, meta = compat(q, q, q)
    assert meta["attempts"] == ["flash", "sdpa"]
    assert "CUDA" in meta["fallback_reason"]
    assert meta["backend"] == AttentionBackend.PYTORCH_SDPA
    torch.testing.assert_close(output, compat._standard_attention(q,q,q))


def test_failed_flash_then_incorrect_sdpa_do_not_escape(monkeypatch):
    compat = FlashAttentionCompat().eval()
    monkeypatch.setattr(compat, "_select_backend", lambda *a: (AttentionBackend.FLASH_ATTENTION, None))
    monkeypatch.setattr(compat, "_pytorch_sdpa", lambda *a: a[0] * 0 + 9)
    q = torch.ones(1, 1, 2, 4)
    out, info = compat(q, q, q)
    assert info["attempts"] == ["flash", "sdpa", "standard"]
    assert "tolerance" in info["fallback_reason"]
    assert info["backend"] == AttentionBackend.STANDARD
    torch.testing.assert_close(out, q)


def test_all_hidden_row_zeros_and_finite_backward():
    for backend in (AttentionBackend.STANDARD, AttentionBackend.PYTORCH_SDPA):
        q = torch.full((1, 1, 3, 2), 500., dtype=torch.float16, requires_grad=True)
        mask = torch.tensor([[False, False, False], [True, False, True], [True, True, True]])
        y, info = FlashAttentionCompat(force_backend=backend).eval()(q,q,q,mask,True)
        assert y.isfinite().all() and y[0,0,0].count_nonzero() == 0
        y.sum().backward()
        assert q.grad.isfinite().all()


def test_flash_on_supported_device():
    import pytest
    if not FlashAttentionCompat.check_backend_availability()["flash"][0]:
        pytest.skip("CUDA Flash backend required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires an eligible CUDA architecture")
    q = torch.zeros(1, 2, 32, 64, dtype=torch.float16, device="cuda")
    y, info = FlashAttentionCompat().eval()(q, q, q+1, is_causal=True)
    assert info["backend"] == AttentionBackend.FLASH_ATTENTION
    torch.testing.assert_close(y, q+1)
