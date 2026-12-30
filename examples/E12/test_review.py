from solution import _pairs

def test_whitespace_uses_alternative_input():
    data = {"instruction": ["   ", "a"], "input": ["b", "c"], "output": ["d", "e"]}
    assert list(_pairs(data)) == [("b", "d"), ("a", "e")]
