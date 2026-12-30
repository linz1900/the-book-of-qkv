from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

for step in (13, 14):
    original = start()
    for _ in range(step):
        update(*original)
    assert len(original[2]) == (3 if step == 13 else 0)
    blob = checkpoint(original, step)
    expected = update(*original)
    torch.rand(41)
    restored, progress = resume(blob)
    actual = update(*restored)
    assert progress == step and actual == expected
    assert original[2] == restored[2]
    for name, w in original[0].state_dict().items():
        assert torch.equal(w, restored[0].state_dict()[name])
    print("step, next IDs and pre-update loss", progress, actual)
