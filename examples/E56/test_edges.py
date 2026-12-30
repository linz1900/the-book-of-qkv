import json
import random
import pytest
from solution import Trainer


def test_reseeded_weight_matches_only_when_rounded():
    live = Trainer([1, 2, 5])
    for _ in range(8):
        live.update()
    raw = live.snapshot()
    other = Trainer(live.data)
    other.restore(raw)
    other.rng = random.Random(42)
    live.update()
    other.update()
    assert round(live.weight, 2) == round(other.weight, 2) == 1.89
    assert live.weight == pytest.approx(1.887032243)
    assert other.weight == pytest.approx(1.887902263)
    broken = json.loads(raw)
    record = next(r for r in broken["parts"] if r["name"] == "rng")
    record["value"][1].pop()
    before = live.snapshot()
    with pytest.raises(ValueError):
        live.restore(json.dumps(broken))
    assert live.snapshot() == before
