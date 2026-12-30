"""Reproduce with python lab/Q82/compare.py. Timings depend on load."""
from pathlib import Path
from runpy import run_path
import torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    compare = run_path(str(Path(__file__).resolve().parents[2]/"python/Q82/solution.py"))["compare_contexts"]
    for row in compare(fixed_target=16):
        print(row)
