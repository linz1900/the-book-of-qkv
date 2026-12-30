from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))


def mock_check(key, answer, gold):
    if key == 4:
        raise TimeoutError("simulated timeout")
    return answer == gold


rows = [
    (1, "FINAL=4", 4),
    (2, "FINAL=5", 4),
    (3, "four", 4),
    (4, "FINAL=4", 4),
]
log, n, acc, cover = assess(rows, mock_check)
assert [x["status"] for x in log] == [
    "correct",
    "wrong",
    "parse_error",
    "checker_error",
]
assert (n, acc, cover) == (2, 0.5, 0.5)
assert log[-1]["reason"] == "TimeoutError"
assert assess(rows[-1:], mock_check)[1:] == (0, None, 0.0)
print(log, n, acc, cover)
