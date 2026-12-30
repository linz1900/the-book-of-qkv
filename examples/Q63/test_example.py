"""Execute the actual problem assertions with pytest in a clean process."""
from pathlib import Path
import runpy
import sys


def test_solution_examples(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parent / "solution.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(path)])
    if not __debug__:
        raise RuntimeError("Do not disable Python assertions.")
    runpy.run_path(str(path), run_name="__main__")
