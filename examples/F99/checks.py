from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

(ids, text, scores), (pid, new_ids, new_text, replay) = round_trip()
assert pid != os.getpid()
assert ids == new_ids == [1, 2]
assert text == new_text == "rain|"
assert len(scores) == len(replay) == 3
for a, b in zip(scores, replay):
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    assert a.argmax() == b.argmax()
print(text, [int(s.argmax()) for s in replay])
