"""Functional checks for both sides of RoPE. Timing is measured on demand."""
import math

import pytest
import torch
from torch import nn

from solution import RoPEGradientAnalyzer, apply_rotary_pos_emb, benchmark_overhead


def test_inverse_rotation_and_visualization(tmp_path):
    q = torch.tensor([[[[1., 2.]]]], requires_grad=True)
    k = torch.tensor([[[[2., 3.]]]], requires_grad=True)
    ids = torch.tensor([[10]])
    qr, kr = apply_rotary_pos_emb(q, k, torch.tensor(0.), torch.tensor(1.))
    a = RoPEGradientAnalyzer(2)
    f = a.analyze_forward(q, k, ids, layer="attn", q_rot=qr, k_rot=kr)
    assert f["q_rot_first_pair"] == [-2., 1.]
    assert f["per_head_stats"][0]["k_norm"] == pytest.approx(math.sqrt(13))
    qr.retain_grad()
    kr.retain_grad()
    (qr @ torch.tensor([3., 4.]) + kr @ torch.tensor([5., 12.])).sum().backward()
    r = a.analyze_backward(q.grad, k.grad, ids, layer="attn",
                           q_rot_grad=qr.grad, k_rot_grad=kr.grad)
    assert r["q_rot_grad_first_pair"] == [3., 4.]
    assert r["q_grad_first_pair"] == [4., -3.]
    assert r["k_grad_first_pair"] == [12., -5.]
    assert r["gradient_norm"] == pytest.approx(math.hypot(5, 13))
    assert not r["has_issues"]
    path = tmp_path / "flow.png"
    fig = a.plot_gradient_flow(path, layer="attn")
    assert path.read_bytes().startswith(b"\x89PNG")
    assert [float(img.get_array()[0, 0]) for ax in fig.axes for img in ax.images] == [5, 5, 13, 13]
    assert len(fig.axes[2].patches) == 2


def test_unbalanced_bins_head_layer_variance_and_reset():
    ids = torch.tensor([[0] + [1] * 9])
    q = torch.tensor([3., 4.]).expand(1, 1, 10, 2)
    k = torch.cat([q, 3 * q], dim=1)
    a = RoPEGradientAnalyzer(2, position_bin_size=1)
    stats = a.analyze_backward(q, k, ids, layer=1)
    first, rest = stats["per_position_stats"].values()
    assert [first["num_samples"], rest["num_samples"]] == [1, 9]
    assert [first["q_grad_norm"], rest["q_grad_norm"]] == [5, 15]
    assert first["q_grad_rms"] == rest["q_grad_rms"] == 5
    assert rest["per_head_stats"][1]["k_grad_rms"] == 15
    assert stats["k_grad_head_variance"] == 25
    assert stats["q_grad_position_variance"] == 0
    assert not stats["has_issues"]
    a.analyze_backward(q * 3, k, ids, layer=2)
    s = a.get_summary()
    assert set(s["per_layer_stats"]) == {1, 2}
    assert s["q_grad_layer_variance"] == pytest.approx(25.)
    a.reset_stats()
    assert a.get_summary()["num_backward_passes"] == 0


@pytest.mark.parametrize("branch", ["q_grad", "k_grad", "q_rot_grad", "k_rot_grad"])
def test_independent_alerts(branch):
    a = RoPEGradientAnalyzer(2)
    x = torch.ones(1, 1, 1, 2)
    names = ("q_grad", "k_grad", "q_rot_grad", "k_rot_grad")
    for value, label in [(None, "Missing"), (0., "Vanishing"), (1e5, "Exploding"),
                         (math.nan, "NaN"), (math.inf, "Inf")]:
        gradients = dict.fromkeys(names, x)
        gradients[branch] = None if value is None else torch.full_like(x, value)
        stats = a.analyze_backward(**gradients, position_ids=torch.tensor([[0]]))
        assert stats["has_issues"] and stats["recommendations"]
        assert all(msg.startswith(branch + ":") for msg in stats["anomalies"])
        assert any(label in msg for msg in stats["anomalies"])
        assert stats["missing_gradients"] == ([branch] if value is None else [])
        if value is None:
            assert stats[branch + "_norm"] is None
        elif value == 0:
            assert stats[branch + "_norm"] == 0


def test_disconnected_loss_and_matched_parameter_ratios():
    p = nn.Parameter(torch.tensor([3., 4.]))
    unused = nn.Parameter(torch.tensor([1000.]))
    zero = nn.Parameter(torch.zeros(1))
    (p @ torch.tensor([6., 8.]) + zero.sum()).backward()
    a = RoPEGradientAnalyzer(2)
    stats = a.analyze_backward(None, None, torch.tensor([[0]]),
                               parameters=dict(p=p, unused=unused, zero=zero))
    assert stats["gradient_norm"] is None and stats["missing_gradients"] == ["q_grad", "k_grad"]
    assert stats["parameter_stats"]["p"]["grad_to_param_ratio"] == 2
    assert stats["parameter_stats"]["unused"]["grad_norm"] is None
    assert stats["parameter_stats"]["zero"]["grad_to_param_ratio"] is None
    assert stats["grad_to_param_ratio"] == pytest.approx(math.sqrt(101) / 5)
    assert a.get_summary()["avg_grad_norm"] is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_long_context_and_large_finite_values(dtype):
    a = RoPEGradientAnalyzer(2)
    x = torch.full((1, 1, 100000, 2), 256., dtype=dtype)
    ids = torch.arange(100000)[None]
    stats = a.analyze_backward(x, x, ids)
    assert len(stats["per_position_stats"]) == 196
    assert stats["k_grad_norm"] == pytest.approx(256 * math.sqrt(200000))
    assert stats["per_position_stats"]["99840-100352"]["num_samples"] == 160


def test_key_position_imbalance_and_disabled_alerts():
    x = torch.ones(1, 1, 2, 2)
    k = x.clone()
    k[:, :, 1] *= 101
    ids = torch.tensor([[0, 1]])
    a = RoPEGradientAnalyzer(2, position_bin_size=1)
    r = a.analyze_backward(x, k, ids)
    assert any("k_grad" in m and "positions" in m for m in r["anomalies"])
    a = RoPEGradientAnalyzer(2, track_positions=False, detect_anomalies=False)
    r = a.analyze_backward(x, None, ids)
    assert "per_position_stats" not in r and not r["anomalies"] and not r["has_issues"]


def test_benchmark_reports_actual_paired_measurements():
    results = benchmark_overhead(steps=2, repeats=1, sample_every=2)
    trial, = results["trials_ms"]
    for mode in ("full", "sampled"):
        assert trial[mode] > 0
        pct = 100 * (trial[mode] / trial["baseline"] - 1)
        assert results[mode + "_overhead_pct"] == pytest.approx(pct)
        assert results[mode + "_below_5pct"] == (pct < 5)
    with pytest.raises(ValueError):
        benchmark_overhead(steps=2, sample_every=3)
