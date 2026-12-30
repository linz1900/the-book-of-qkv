"""Inspect Q/K on both sides of a split-half RoPE rotation.

Run python solution.py --plot flow.png --benchmark for a CPU demonstration.
Retain gradients of non-leaf tensors on monitored steps before calling backward.
Pass None for an unconnected branch. Omit rotated arguments if not observed.
"""

import argparse
import math
import statistics
import time
from typing import Optional, Tuple

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Pair channel i with i + D/2."""
    if x.size(-1) % 2:
        raise ValueError("RoPE needs an even head dimension")
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Use the same angle on each half of every channel pair."""
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


_UNOBSERVED = object()


def _variance(values):
    """Population variance over the groups with finite measurements."""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return statistics.pvariance(finite) if finite else None


def _parameter_stats(parameters):
    """Pair each parameter with its own gradient, never an activation gradient."""
    rows = {}
    for name, p in parameters.items():
        weight = p.float().norm().item()
        grad = None if p.grad is None else p.grad.float().norm().item()
        rows[name] = dict(parameter_norm=weight, grad_norm=grad,
                          grad_to_param_ratio=grad / weight if grad is not None and weight else None)
    paired = [r for r in rows.values() if r["grad_norm"] is not None]
    weight = math.hypot(*(r["parameter_norm"] for r in paired))
    grad = math.hypot(*(r["grad_norm"] for r in paired))
    return dict(parameter_stats=rows, parameter_norm=weight if paired else None,
                parameter_grad_norm=grad if paired else None,
                grad_to_param_ratio=grad / weight if weight else None)


class RoPEGradientAnalyzer:
    """Record detached statistics for [batch, heads, tokens, head_dim] tensors.

    Layers are user-provided IDs. For group RMS, divide the L2 norm by
    sqrt(token count). A whole token includes all available heads. Set
    position_bin_size=1 to group by exact position, including repeated IDs.
    """

    def __init__(self, head_dim: int, track_positions: bool = True,
                 detect_anomalies: bool = True, position_bin_size: int = 512):
        if head_dim < 2 or head_dim % 2:
            raise ValueError("head_dim must be even and positive")
        if not isinstance(position_bin_size, int) or position_bin_size < 1:
            raise ValueError("position_bin_size must be a positive integer")
        self.head_dim = head_dim
        self.track_positions = track_positions
        self.detect_anomalies = detect_anomalies
        self.position_bin_size = position_bin_size
        self.reset_stats()

    def reset_stats(self):
        self.forward_stats = []
        self.backward_stats = []
        self.anomaly_history = []

    def _bins(self, positions, stats):
        """One reduction index per token even when position IDs are sparse."""
        width = self.position_bin_size
        first, last = positions.min().item(), positions.max().item()
        stats.update(min_position=first, max_position=last, position_range=last - first)
        bins, index, counts = torch.unique(
            (positions.long().flatten() - first) // width,
            sorted=True, return_inverse=True, return_counts=True)
        rows = {}
        for i, size in zip(bins.tolist(), counts.tolist()):
            start = first + i * width
            rows[f"{start}-{start + width}"] = dict(num_samples=size, per_head_stats={})
        stats["per_position_stats"] = rows
        return index

    @staticmethod
    def _groups(x, name, stats, index):
        """Reduce energy and signed sums over D, then merge tokens by bin."""
        batch, heads, length, dim = x.shape
        # [B,T,H,2]. Keep reductions on device and transfer only the summaries.
        token = torch.stack((x.square().sum(-1), x.sum(-1)), -1).transpose(1, 2)
        totals = token.sum((0, 1))
        energy = totals[:, 0]
        head_rms = (energy / (batch * length)).sqrt().tolist()
        stats[name + "_head_variance"] = _variance(head_rms)
        for h, (e, s) in enumerate(totals.tolist()):
            group = stats["per_head_stats"].setdefault(h, {})
            group[name + "_norm"] = math.sqrt(e)
            group[name + "_rms"] = head_rms[h]
            group[name + "_mean"] = s / (batch * length * dim)

        if index is None:
            return
        rows = stats["per_position_stats"]
        by_bin = x.new_zeros((len(rows), heads, 2))
        by_bin.index_add_(0, index.to(x.device), token.reshape(-1, heads, 2))
        for row, values in zip(rows.values(), by_bin.tolist()):
            n = row["num_samples"]
            total, signed = 0., 0.
            for h, (e, s) in enumerate(values):
                total += e
                signed += s
                group = row["per_head_stats"].setdefault(h, {})
                group[name + "_norm"] = math.sqrt(e)
                group[name + "_rms"] = math.sqrt(e / n)
                group[name + "_mean"] = s / (n * dim)
            row[name + "_norm"] = math.sqrt(total)
            row[name + "_rms"] = math.sqrt(total / n)
            row[name + "_mean"] = signed / (n * heads * dim)
        stats[name + "_position_variance"] = _variance(
            row[name + "_rms"] for row in rows.values())

    def _record(self, values, positions, layer, backward):
        if positions.ndim != 2 or not positions.numel() or positions.dtype not in (
                torch.int32, torch.int64):
            raise ValueError("position_ids must be a nonempty [B,T] integer tensor")
        stats = dict(layer=layer, per_head_stats={}, anomalies=[], recommendations=[],
                     missing_gradients=[], observed=[])
        index = self._bins(positions, stats) if self.track_positions else None

        def warn(issue, action):
            if self.detect_anomalies:
                stats["anomalies"].append(f"{name}: {issue}")
                stats["recommendations"].append(f"{name}: {action}")

        for name, raw in values.items():
            if raw is _UNOBSERVED:
                continue
            if raw is None:
                if not backward:
                    raise ValueError(f"missing forward tensor {name}")
                stats["missing_gradients"].append(name)
                for suffix in ("_norm", "_mean", "_std", "_rms", "_min_dim", "_max_dim"):
                    stats[name + suffix] = None
                warn("Missing gradient", "Check the loss path, detach and retain_grad().")
                continue
            if (raw.ndim != 4 or raw.shape[::2] != positions.shape or not raw.size(1)
                    or raw.size(-1) != self.head_dim or not raw.is_floating_point()):
                raise ValueError(f"{name} must be floating point [B,H,T,{self.head_dim}]")
            other = name.replace("_rot", "")
            if other != name and values[other] is not None and values[other].shape != raw.shape:
                raise ValueError(f"mismatched shapes for {name} and {other}")

            # Upcast before reductions, especially before squaring fp16 values.
            x = raw.float() if raw.dtype in (torch.float16, torch.bfloat16) else raw
            stats["observed"].append(name)
            norm = x.norm().item()
            stats[name + "_norm"] = norm
            stats[name + "_rms"] = norm / math.sqrt(positions.numel())
            stats[name + "_mean"] = x.mean().item()
            stats[name + "_std"] = x.std().item()
            stats[name + "_first_pair"] = x[0, 0, 0, ::self.head_dim // 2].tolist()
            self._groups(x, name, stats, index)

            # A finite norm rules out both NaN and infinity.
            nonfinite = not math.isfinite(norm)
            nan = nonfinite and torch.isnan(x).any().item()
            inf = nonfinite and torch.isinf(x).any().item()
            stats[name + "_has_nan"] = nan
            stats[name + "_has_inf"] = inf
            if nan:
                warn("contains NaN", "Inspect fully masked rows and invalid operations.")
            if inf:
                warn("contains Inf", "Check loss scaling and overflow in lower precision.")
            if nonfinite and not (nan or inf):
                warn("Norm overflow", "Repeat the reduction in higher precision.")
            if not backward:
                continue

            per_dim = x.abs().mean((0, 1, 2))
            stats[name + "_min_dim"] = per_dim.min().item()
            stats[name + "_max_dim"] = per_dim.max().item()
            if nonfinite or not self.detect_anomalies:
                continue
            if norm < 1e-7:
                warn("Vanishing gradients", "Check loss scaling and masked tokens.")
            if norm > 1e4:
                warn("Exploding gradients", "Check learning rate and clip finite gradients.")
            dead = (per_dim < 1e-8).sum().item()
            if dead > self.head_dim * 0.1:
                warn(f"{dead}/{self.head_dim} near-zero dimensions",
                     "Check the rotary dimension ratio and attention mask.")
            for axis, groups in [("positions", stats.get("per_position_stats", {})),
                                 ("heads", stats["per_head_stats"])]:
                levels = {k: r[name + "_rms"] for k, r in groups.items() if name + "_rms" in r}
                if levels and max(levels.values()) > 100 * min(levels.values()):
                    low, high = min(levels, key=levels.get), max(levels, key=levels.get)
                    warn(f"Large gradient variance across {axis} (low {low}, high {high})",
                         f"Compare valid token counts and masks for {axis} {low} and {high}.")

        stats["has_issues"] = bool(stats["anomalies"])
        return stats

    @torch.no_grad()
    def analyze_forward(self, q, k, position_ids, *, layer=0,
                        q_rot=_UNOBSERVED, k_rot=_UNOBSERVED):
        """Optionally include post-rotation tensors from the same pass."""
        stats = self._record(dict(q=q, k=k, q_rot=q_rot, k_rot=k_rot),
                             position_ids, layer, False)
        self.forward_stats.append(stats)
        return stats

    @torch.no_grad()
    def analyze_backward(self, q_grad: Optional[torch.Tensor], k_grad: Optional[torch.Tensor],
                         position_ids, *, layer=0, q_rot_grad=_UNOBSERVED,
                         k_rot_grad=_UNOBSERVED, parameters=None):
        """Supply a name-to-Parameter mapping after backward, before zero_grad.

        gradient_norm combines the available input gradients only. The parameter
        ratio uses matched parameters with gradients. Zero denominators give None.
        """
        values = dict(q_grad=q_grad, k_grad=k_grad, q_rot_grad=q_rot_grad, k_rot_grad=k_rot_grad)
        stats = self._record(values, position_ids, layer, True)
        norms = [n for n in (stats["q_grad_norm"], stats["k_grad_norm"]) if n is not None]
        stats["gradient_norm"] = math.hypot(*norms) if norms else None
        if parameters is not None:
            stats.update(_parameter_stats(parameters))
        self.backward_stats.append(stats)
        self.anomaly_history.append(stats["anomalies"])
        return stats

    def get_summary(self):
        """Compare the last observation of each layer within the current window.

        Reset before a new step for a strictly same-step comparison. Missing and
        nonfinite observations have separate flags and are excluded from averages.
        """
        records = self.backward_stats
        summary = dict(num_forward_passes=len(self.forward_stats),
                       num_backward_passes=len(records),
                       total_anomalies=sum(map(len, self.anomaly_history)))
        if records:
            issues = sum(s["has_issues"] for s in records)
            latest = {s["layer"]: s for s in records}
            summary.update(passes_with_issues=issues, issue_rate=issues / len(records),
                           per_layer_stats=latest)
            for key in ("q_grad", "k_grad", "q_rot_grad", "k_rot_grad"):
                values = [r.get(key + "_norm") for r in records]
                valid = [x for x in values if x is not None and math.isfinite(x)]
                summary["avg_" + key + "_norm"] = statistics.fmean(valid) if valid else None
                summary[key + "_layer_variance"] = _variance(
                    r.get(key + "_rms") for r in latest.values())
                if key == "q_grad":  # Backward-compatible Q-only fields.
                    summary.update(avg_grad_norm=summary["avg_q_grad_norm"],
                                   min_grad_norm=min(valid, default=None),
                                   max_grad_norm=max(valid, default=None))
        return summary

    def plot_gradient_flow(self, path, *, layer=None):
        """Save paired heatmaps and the first channel pair of each branch."""
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyArrowPatch

        stats = next((r for r in reversed(self.backward_stats)
                      if layer is None or r["layer"] == layer), None)
        if not stats or not stats.get("per_position_stats"):
            raise ValueError("record a backward pass with track_positions=True first")
        rows = stats["per_position_stats"]
        fig = Figure(figsize=(11.6, 6.4), layout="constrained")
        axes = fig.subplots(2, 3, width_ratios=(1, 1, 0.72))
        fig.suptitle(f"RoPE gradients   /   layer {stats['layer']}   /   backward flow")
        for i, branch in enumerate(("q", "k")):
            keys = (branch + "_rot_grad", branch + "_grad")
            fields = [key + "_rms" for key in keys]
            peak = max((h[f] for r in rows.values() for h in r["per_head_stats"].values()
                        for f in fields if f in h and math.isfinite(h[f])), default=0.) or 1.
            vector_ax = axes[i, 2]
            vectors = []
            for j, key in enumerate(keys):
                ax = axes[i, j]
                ax.set_title(branch.upper() + ("  •  output gradient" if j == 0 else "  •  input gradient"))
                if key not in stats["observed"]:
                    label = "Missing gradient" if key in stats["missing_gradients"] else "Not recorded"
                    ax.text(.5, .5, label, ha="center", va="center")
                    ax.set_axis_off()
                    continue
                arr = [[r["per_head_stats"][h][fields[j]] for r in rows.values()]
                       for h, s in stats["per_head_stats"].items() if fields[j] in s]
                image = ax.imshow(arr, aspect="auto", vmin=0, vmax=peak, cmap="viridis",
                                  interpolation="nearest")
                fig.colorbar(image, ax=ax, label="RMS L2 per token")
                ticks = range(0, len(rows), math.ceil(len(rows) / 5))
                ax.set_xticks(list(ticks), [list(rows)[t] for t in ticks], rotation=25, ha="right")
                ax.set_yticks(range(0, len(arr), math.ceil(len(arr) / 8)))
                ax.set(xlabel="Position range [start, end)", ylabel="Head")
                x, y = stats[key + "_first_pair"]
                if math.isfinite(x) and math.isfinite(y):
                    vectors.append((x, y, ("output", "input")[j], ("#177b87", "#c65325")[j]))
            extent = 1.25 * max((math.hypot(x, y) for x, y, *_ in vectors), default=0.) or 1.
            vector_ax.axhline(0, color=".85")
            vector_ax.axvline(0, color=".85")
            vector_ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal",
                          title="Token 0 · H0 · pair 0")
            for x, y, label, color in vectors:
                vector_ax.add_patch(FancyArrowPatch((0, 0), (x, y), arrowstyle="-|>",
                                                    color=color, lw=2, mutation_scale=12, label=label))
            if vectors:
                vector_ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19),
                                 ncol=2, frameon=False, fontsize=8)
        fig.savefig(path, dpi=130)
        return fig


def _attention_step(device):
    """Build one repeatable workload shared by all benchmark modes."""
    batch, heads, length, dim = 2, 4, 128, 32
    width = heads * dim
    x = torch.randn(batch, length, width, device=device, requires_grad=True)
    projections = nn.ModuleDict({name: nn.Linear(width, width, bias=False)
                                 for name in ("query", "key")}).to(device)
    ids = torch.arange(1, length + 1, device=device).expand(batch, -1)
    freq = 10000. ** (-torch.arange(0, dim, 2, device=device) / dim)
    phase = (ids[:, None, :, None] * freq).repeat(1, 1, 1, 2)
    cos, sin = phase.cos(), phase.sin()
    analyzer = RoPEGradientAnalyzer(dim, position_bin_size=16)

    def split(t):
        return t.view(batch, length, heads, dim).transpose(1, 2)

    def step(monitor):
        projections.zero_grad(set_to_none=True)
        x.grad = None
        q, k = split(projections.query(x)), split(projections.key(x))
        qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
        if monitor:
            analyzer.reset_stats()
            analyzer.analyze_forward(q, k, ids, q_rot=qr, k_rot=kr)
            for value in (q, k, qr, kr):
                value.retain_grad()
        out = nn.functional.scaled_dot_product_attention(qr, kr, split(x))
        loss = out.square().sum() / (batch * length)
        loss.backward()
        if monitor:
            analyzer.analyze_backward(q.grad, k.grad, ids, q_rot_grad=qr.grad,
                                      k_rot_grad=kr.grad, parameters=dict(projections.named_parameters()))
        return loss.detach()

    return step, analyzer


def benchmark_overhead(*, device="cpu", steps=128, repeats=5, sample_every=128):
    """Time identical training passes without optimizer updates or plotting.

    Report medians of paired overheads, alternating order across trials. Sampling
    starts on step zero. Every window must contain a whole number of periods.
    """
    if min(steps, repeats, sample_every) < 1 or steps % sample_every:
        raise ValueError("positive counts required, steps must be divisible by sample_every")
    device = torch.device(device)
    step, _ = _attention_step(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def timed(period):
        sync()
        start = time.perf_counter()
        for i in range(steps):
            step(bool(period) and i % period == 0)
        sync()
        return (time.perf_counter() - start) * 1000 / steps

    for _ in range(3):
        step(False)
        step(True)
    modes = [("baseline", 0), ("full", 1), ("sampled", sample_every)]
    trials = []
    for trial in range(repeats):
        offset = trial % len(modes)
        trials.append({k: timed(p) for k, p in modes[offset:] + modes[:offset]})
    report = dict(device=str(device), steps=steps, repeats=repeats, sample_every=sample_every,
                  trials_ms=trials)
    for name, period in modes:
        report[name + "_ms"] = statistics.median(t[name] for t in trials)
        if period:
            pct = statistics.median(100 * (t[name] / t["baseline"] - 1) for t in trials)
            report[name + "_overhead_pct"] = pct
            report[name + "_below_5pct"] = pct < 5
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="PNG", help="save gradient flow figure")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sample-every", type=int, default=128)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(78)
    step, analyzer = _attention_step(args.device)
    step(True)
    stats = analyzer.backward_stats[-1]
    for key in ("q_grad_norm", "q_rot_grad_norm", "k_grad_norm", "k_rot_grad_norm",
                "grad_to_param_ratio", "anomalies"):
        print(key, stats[key])
    if args.plot:
        analyzer.plot_gradient_flow(args.plot)
        print("Saved", args.plot)
    if args.benchmark:
        import json
        print(json.dumps(benchmark_overhead(device=args.device, steps=args.steps,
                                            repeats=args.repeats, sample_every=args.sample_every),
                         indent=2))
