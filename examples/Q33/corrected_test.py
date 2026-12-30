import torch
from solution import FixedRoPE

def test_second_order_gradient():
    x=torch.randn(2,10,8,64,requires_grad=True)
    y=FixedRoPE(64)(x)
    linear=torch.autograd.grad(y.sum(),x,create_graph=True,retain_graph=True)[0]
    assert torch.isfinite(linear).all()
    if linear.requires_grad:
        # Some differentiable backends represent even a constant by a graph.
        curvature = torch.autograd.grad(linear.sum(), x, retain_graph=True, allow_unused=True)[0]
        if curvature is not None:
            torch.testing.assert_close(curvature, torch.zeros_like(x))
    grad=torch.autograd.grad(y.square().sum(),x,create_graph=True)[0]
    second=torch.autograd.grad(grad.sum(),x)[0]
    torch.testing.assert_close(second, torch.full_like(x,2))


def test_computation_speed(record_property):
    """Measure timing separately. Set ROPE_BUDGET_MS to enforce a local budget."""
    import time, os
    x=torch.randn(4,512,8,64)
    rope=FixedRoPE(64)
    before=rope(x)
    start=time.perf_counter()
    for _ in range(10):
        after=rope(x)
    ms=(time.perf_counter()-start)*100
    torch.testing.assert_close(after,before)
    print("CPU milliseconds per forward",ms)
    record_property("cpu_ms",ms)
    if "ROPE_BUDGET_MS" in os.environ:
        assert ms < float(os.environ["ROPE_BUDGET_MS"])
