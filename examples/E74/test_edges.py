from solution import Cache


def test_three_cycle_distinguishes_gather_from_scatter():
    cache = Cache("ABC", 2)
    for i, name in enumerate("ABC", 1):
        cache.append(name, [(i, 10*i), (i, 10*i+1)])
    ids, layers = cache.reorder([2, 0, 1])
    assert ids == ["C", "A", "B"]
    assert [[r[0][1] for r in layer] for layer in layers] == [[30, 10, 20], [31, 11, 21]]
    cache.append("A", [(4, 40), (4, 41)])
    for i, layer in enumerate(layers):
        assert list(map(len, layer)) == [1, 2, 1]
        assert layer[1][-1] == (4, 40+i)
