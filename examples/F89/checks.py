from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

assert head_size(**cpu) == 8
assert head_size(**trial_8gb) == 32
for bad in (
    dict(width=17),
    dict(heads=0),
    dict(context=-1),
    dict(layers=1.5),
):
    try:
        head_size(**{**cpu, **bad})
    except ValueError:
        continue
    raise AssertionError(f"accepted {bad}")
print(head_size(**cpu), head_size(**trial_8gb))
