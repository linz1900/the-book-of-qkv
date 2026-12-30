import torch
from solution import RoPEGradientAnalyzer


def test_exact_hundredfold_bin_boundary():
    monitor = RoPEGradientAnalyzer(2, position_bin_size=2)
    ids = torch.tensor([[7, 8], [8, 9]])
    q = torch.tensor([3., 4.]).expand(2, 1, 2, 2)
    for factor in [100, 101]:
        k = q.clone()
        k[1, 0, 1] *= factor
        result = monitor.analyze_backward(q, k, ids)
        rows = result["per_position_stats"]
        assert rows["7-9"]["num_samples"] == 3
        assert rows["7-9"]["k_grad_rms"] == 5
        assert rows["9-11"]["k_grad_rms"] == 5 * factor
        flags = result["anomalies"]
        if factor == 100:
            assert not flags
        else:
            assert len(flags) == 1 and flags[0].startswith("k_grad") and "positions" in flags[0]
