from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

frozen_shift, adapter_shift = audit_step()
print(frozen_shift, adapter_shift)
assert frozen_shift == 0
assert adapter_shift > 0
