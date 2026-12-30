from solution import Call, first_mismatch, train_step


def test_wrong_root_before_missing_tail():
    a = Call("reduce", (4,), "fp32", 0)
    b = Call("broadcast", (4,), "fp32", 0)
    c = Call("broadcast", (4,), "fp32", 1)
    assert first_mismatch({0: [a,b,a], 1: [a,c,a]}) == (1, {0: b, 1: c})
    assert first_mismatch({0: [a,b,a], 1: [a,c]}) == (1, {0: b, 1: c})
    assert first_mismatch({0: [a,b,a], 1: [a,b]}) == (2, {0: a, 1: None})


def test_zero_is_a_participant():
    for v, want, event in [(0, 2, "reduce.done"), (None, None, "skip_all")]:
        result, trace = train_step([2, v, 4])
        assert result == [want] * 3
        assert all(log[-1] == event for log in trace.values())
