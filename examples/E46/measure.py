"""Compare E46 updates with dropout, momentum and inputs requiring no gradient.

python measure.py [cpu|cuda]
This experiment measures allocated CUDA bytes if available. CPU has no peak here.
"""
import gc
import json
from statistics import median
import sys
import time

import torch
from torch import nn

from solution import CheckpointedModel


def trial(device, checkpoint):
    cuda = device == 'cuda'
    torch.manual_seed(7)
    # Never reuse one module instance at multiple positions in the sequence.
    net = nn.Sequential(*[layer for _ in range(8)
                          for layer in (nn.Linear(128, 128), nn.GELU(), nn.Dropout(.15))]).to(device)
    wrapped = CheckpointedModel(net, checkpoint, 4)
    opt = torch.optim.SGD(net.parameters(), lr=.03, momentum=.9)
    x = torch.randn(512, 128, device=device)
    target = torch.randn_like(x)
    assert not x.requires_grad
    times, peaks, outputs = [], [], []
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        y = wrapped.forward(x)
        loss = (y - target).square().mean()
        loss.backward()
        opt.step()
        if cuda:
            torch.cuda.synchronize()
        elapsed = 1e3 * (time.perf_counter() - t)
        if step >= 2:
            times.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated())
        trace = {'out': y.detach().cpu().clone(), 'loss': loss.detach().cpu().clone()}
        for name, p in net.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), name
            trace['grad.' + name] = p.grad.detach().cpu().clone()
            trace['weight.' + name] = p.detach().cpu().clone()
            trace['momentum.' + name] = opt.state[p]['momentum_buffer'].detach().cpu().clone()
        outputs.append(trace)
        del y, loss
    return outputs, {'median_ms': median(times), 'peak_allocated_bytes': max(peaks, default=None)}


def compare(device='cpu'):
    if device not in ('cpu', 'cuda') or device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('choose cpu or an available cuda device')
    torch.set_num_threads(1)
    reference, plain = trial(device, False)
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    candidate, segmented = trial(device, True)
    for before, after in zip(reference, candidate, strict=True):
        assert before.keys() == after.keys()
        for key in before:
            torch.testing.assert_close(before[key], after[key], rtol=1e-5, atol=1e-6)
    p, q = plain['peak_allocated_bytes'], segmented['peak_allocated_bytes']
    saving = None if p is None else (p - q) / p
    return dict(device=device, torch=torch.__version__, matched_steps=len(reference),
                warmup=2, measured=3, plain=plain, checkpointed=segmented,
                saving=saving, meets_30_percent=None if saving is None else saving >= .3)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
