"""Measure the selected phase rows including lookup locking and index checks."""
import statistics
import time
from pathlib import Path
from runpy import run_path
import torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    Manager = run_path(str(Path(__file__).resolve().parents[2]/'python/Q80/solution.py'))['RoPECacheManager']
    torch.manual_seed(198)
    cache = Manager(64, 2048)
    ids = torch.randint(0, 2048, (2, 128))
    def direct():
        rate = 1 / (10000. ** (torch.arange(0,64,2).float()/64))
        angle = ids[:,None,:,None] * rate
        return tuple(torch.cat((part, part), -1) for part in (angle.cos(), angle.sin()))
    def lookup():
        return cache.get_cached_rope(ids)
    torch.testing.assert_close(lookup(), direct(), rtol=0, atol=0)
    for _ in range(10):
        lookup()
        direct()
    times = {'lookup': [], 'direct': []}
    for i in range(6):
        for method in ((lookup,direct) if i%2 == 0 else (direct,lookup)):
            start = time.perf_counter_ns()
            for _ in range(200):
                method()
            times[method.__name__].append((time.perf_counter_ns() - start)/200/1000)
    print(torch.__version__, torch.get_num_threads(), 'CPU thread, seed 198')
    print('trial means in microseconds', times)
    print('median microseconds', {k:statistics.median(t) for k,t in times.items()})
