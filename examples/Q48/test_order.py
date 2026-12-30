from copy import deepcopy
import pytest
from solution import Trainer


def test_next_draw_and_changed_order():
    m = Trainer([1,2,5],42)
    for _ in range(8):
        m.update()
    raw = m.snapshot()
    assert m.data[m.cursor % 3] == 5
    assert deepcopy(m.rng).uniform(-.1,.1) == pytest.approx(-.015615636062945915)
    other = Trainer([1,5,2],123)
    before = other.snapshot()
    with pytest.raises(ValueError):
        other.restore(raw)
    assert other.snapshot() == before

def test_boolean_version():
    import json
    t=Trainer([1])
    original=t.snapshot()
    with pytest.raises(ValueError):
        t.restore(json.dumps(dict(json.loads(original),version=True)).encode())
    assert t.snapshot()==original
