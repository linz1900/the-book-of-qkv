"""Run as python test_release.py. Negative tests never edit the original sample."""

from pathlib import Path
import shutil
import tempfile

from project import verify


def main():
    sample = Path(__file__).resolve().parent / "sample"
    verify(sample)
    for name in ("vocab.json", "base.pt", "decision.json"):
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / "broken"
            shutil.copytree(sample, copy)
            if name == "vocab.json":
                (copy / name).unlink()
            else:
                with (copy / name).open("ab") as out:
                    out.write(b"changed")
            try:
                verify(copy)
            except ValueError as e:
                assert name in str(e)
            else:
                raise AssertionError(name)
            print("Rejected:", name)


if __name__ == "__main__":
    main()
