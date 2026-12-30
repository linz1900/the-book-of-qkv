from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

import os

if "MLE_RELEASE" in os.environ:
    report = accept(os.environ["MLE_RELEASE"])
else:
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "model"
        publish(root)
        report = accept(root)
        (root / "vocab.json").unlink()
        try:
            accept(root)
        except FileNotFoundError as error:
            assert error.args == ("vocab.json",)
        else:
            raise AssertionError("missing vocabulary went unnoticed")
assert report["adapter"] == [3, 2]
assert report["api_cases"] == 4
print(report)
