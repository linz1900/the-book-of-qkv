"""One CPU thread. Run from book with python lab/Q78/monitor.py."""
from pathlib import Path
from runpy import run_path
import torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    bench = run_path(str(Path(__file__).resolve().parents[2]/'python/Q78/solution.py'))['benchmark_overhead']
    torch.manual_seed(198)
    print(torch.__version__, torch.get_num_threads(), 'CPU thread, seed 198')
    print(bench())
