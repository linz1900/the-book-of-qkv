from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

users = np.repeat(np.arange(12), 4)
labels = users % 2
random_rows = evaluate(users, labels, False)
by_user = evaluate(users, labels, True)
assert all(common and score == 1.0 for _, common, score in random_rows)
assert all(not common and score == 0.5 for _, common, score in by_user)
for rows in [random_rows, by_user]:
    checked = np.concatenate([valid for valid, _, _ in rows])
    assert np.array_equal(np.sort(checked), np.arange(len(users)))
    print([(len(common), score) for _, common, score in rows])
