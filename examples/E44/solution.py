"""
RoPE Implementation Efficiency Benchmark

Key insight: Compare different implementation strategies for performance.
"""

import torch
import time
from typing import Dict


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RoPEBenchmark:
    """Benchmark different RoPE implementations."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        if type(head_dim) is not int or head_dim <= 0 or head_dim % 2:
            raise ValueError("expected a positive even width")
        if not 1 <= theta <= torch.finfo(torch.float32).max:
            raise ValueError("benchmark base outside [1, FP32 max]")
        self.head_dim = head_dim
        self.theta = theta

    def _angles(self, q, k, position_ids):
        if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
            raise ValueError("Expected compatible [batch, heads, length, width] tensors")
        if self.head_dim <= 0 or self.head_dim % 2 or self.head_dim != q.shape[-1]:
            raise ValueError("Invalid head width")
        if not q.is_floating_point() or q.dtype != k.dtype or q.device != k.device:
            raise ValueError("Dtype or device mismatch")
        if position_ids.shape != (q.shape[0], q.shape[2]) or position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer positions [batch, length]")
        d = torch.float64 if q.dtype == torch.float64 else torch.float32
        powers = torch.arange(0, self.head_dim, 2, device=q.device, dtype=d) / self.head_dim
        pos = position_ids.to(device=q.device, dtype=d)[:, None, :, None]
        return pos * self.theta ** (-powers)

    def rope_standard(self, q, k, position_ids):
        angles = self._angles(q, k, position_ids).repeat(1, 1, 1, 2)
        c, s = angles.cos(), angles.sin()
        return tuple((x * c + rotate_half(x) * s).to(x.dtype) for x in (q, k))

    def rope_complex(self, q, k, position_ids):
        angles = self._angles(q, k, position_ids)
        unit = torch.polar(torch.ones_like(angles), angles)

        def rotate(x):
            left, right = x.to(angles.dtype).chunk(2, dim=-1)
            out = torch.complex(left, right) * unit
            return torch.cat((out.real, out.imag), -1).to(x.dtype)

        return rotate(q), rotate(k)

    def rope_matrix(self, q, k, position_ids):
        angles = self._angles(q, k, position_ids)
        c, s = angles.cos(), angles.sin()
        matrix = torch.stack([c, -s, s, c], -1).unflatten(-1, (2, 2))

        def rotate(x):
            pairs = torch.stack(x.to(angles.dtype).chunk(2, dim=-1), -1)
            out = (matrix @ pairs.unsqueeze(-1)).squeeze(-1)
            return torch.cat(out.unbind(-1), dim=-1).to(x.dtype)

        return rotate(q), rotate(k)

    @torch.no_grad()
    def benchmark_implementation(self, method: str, batch_size: int, seq_len: int,
                                 num_iterations: int = 100,
                                 device: str = "cpu") -> dict[str, float | str | None]:
        if min(batch_size, seq_len, num_iterations) <= 0:
            raise ValueError("Positive sizes and iterations required")
        methods = {"standard": self.rope_standard, "complex": self.rope_complex,
                   "matrix": self.rope_matrix}
        if method in ("compiled", "fused"):
            # Compilation can fuse operations. Check actual fusion in a GPU profiler.
            if not hasattr(torch, "compile"):
                raise RuntimeError("This build has no torch.compile")
            run = torch.compile(self.rope_standard, fullgraph=True)
        elif method in methods:
            run = methods[method]
        else:
            raise ValueError(f"Unknown method: {method}")
        dev = torch.device(device)
        gen = torch.Generator(device=dev).manual_seed(42)
        shape = (batch_size, 16, seq_len, self.head_dim)
        q, k = [torch.randn(shape, generator=gen, device=dev) for _ in range(2)]
        p = torch.arange(seq_len, device=dev).expand(batch_size, -1)
        ref = self.rope_standard(q, k, p)
        for actual, expected in zip(run(q, k, p), ref, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
        del ref, actual, expected
        for _ in range(10):
            run(q, k, p)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            initial = torch.cuda.memory_allocated(dev)
        start = time.perf_counter()
        for _ in range(num_iterations):
            run(q, k, p)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start
        if elapsed <= 0:
            raise RuntimeError("Increase the iteration count")
        return {"method": method, "elapsed_time": elapsed,
                "throughput": batch_size * seq_len * num_iterations / elapsed,
                "avg_latency": elapsed / num_iterations,
                "peak_extra_bytes": (torch.cuda.max_memory_allocated(dev) - initial
                                     if dev.type == "cuda" else None)}


    @torch.no_grad()
    def profile_trace(self, method, path, device="cpu", length=128, iterations=5):
        """Export a profiler trace. A CPU trace cannot establish GPU fusion."""
        from torch.profiler import profile, ProfilerActivity, record_function
        if min(length, iterations) < 1:
            raise ValueError("positive length and iterations required")
        dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("use cpu or cuda")
        methods = {"standard":self.rope_standard, "matrix":self.rope_matrix,
                   "complex":self.rope_complex}
        if method in ("compiled", "fused"):
            run = torch.compile(self.rope_standard, fullgraph=True)
        elif method in methods:
            run = methods[method]
        else:
            raise ValueError("unknown variant")
        activities = [ProfilerActivity.CPU]
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            activities.append(ProfilerActivity.CUDA)
        gen = torch.Generator(device=dev).manual_seed(83)
        q, k = [torch.randn(1, 4, length, self.head_dim, device=dev,
                             generator=gen) for _ in range(2)]
        pos = torch.arange(length, device=dev)[None]
        torch.testing.assert_close(run(q, k, pos), self.rope_standard(q,k,pos),
                                   rtol=1e-4, atol=2e-5)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        with profile(activities=activities, record_shapes=True, profile_memory=True) as trace:
            for _ in range(iterations):
                with record_function("rope/" + method):
                    run(q, k, pos)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        trace.export_chrome_trace(str(path))
        order = "self_cuda_time_total" if dev.type == "cuda" else "self_cpu_time_total"
        return trace.key_averages().table(sort_by=order, row_limit=12)


if __name__ == "__main__":
    print("=== RoPE Implementation Benchmark ===\n")

    benchmark = RoPEBenchmark(head_dim=64)

    for method in ["standard", "complex", "matrix"]:
        results = benchmark.benchmark_implementation(
            method=method,
            batch_size=4,
            seq_len=128,
            num_iterations=100,
        )

        print(f"{method:10s}: {results['elapsed_time']:.4f}s, "
              f"{results['throughput']:.0f} tokens/s")

    print("\n=== All tests passed ===")
