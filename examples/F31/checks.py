from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.testing.assert_close(old, target)
torch.testing.assert_close(deeper(x), old)
# Inserting ReLU changes what the block can transmit.
assert not torch.allclose(head(x.relu()), old)
