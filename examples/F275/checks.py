from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

base, _ = pretrain()
model = merge(base, adapt(base))
cached, full = Sessions(model), Sessions(model, False)
alone = {key: Sessions(model) for key in "AB"}
turns = [
    ("A", "ab", 2),
    ("B", "ab", 2),
    ("A", "c?", 1),
    ("B", "a?", 2),
    ("B", "ca", 3),
    ("A", "b", 2),
]
replies = []
for key, prompt, limit in turns:
    result = request(cached, key, prompt, limit)
    assert result == request(full, key, prompt, limit)
    assert result == request(alone[key], key, prompt, limit)
    assert result[0] == 200 and len(result[1]["text"]) == limit
    history, _ = full.sessions[key]
    tail, state = cached.sessions[key]
    assert history[-1] == tail
    _, expected = model(encode([history[:-1]]))
    torch.testing.assert_close(state, expected, atol=1e-6, rtol=1e-5)
    replies.append(result[1]["text"])
assert replies[0] == replies[1]
assert not torch.equal(cached.sessions["A"][1], cached.sessions["B"][1])
previous = cached.sessions["A"]
assert request(cached, "A", "!", 1)[0] == 400
assert cached.sessions["A"] is previous
print(replies)
probe = Sessions(model)
request(probe, "A", "a", 1)
assert request(probe, "B", "?", 2) == request(Sessions(model), "B", "?", 2)
