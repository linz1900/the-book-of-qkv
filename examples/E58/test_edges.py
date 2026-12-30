import pytest
from solution import Loader, update

ORDERS = [[4, 1, 3, 0, 2], [2, 0, 3, 1, 4]]


@pytest.mark.parametrize("drop,following,weight", [
    (False, (0, 4, [2]), 10096), (True, (1, 0, [2, 0]), 70672)])
def test_same_first_id_different_batch(tmp_path, drop, following, weight):
    data, state = Loader(ORDERS, 2, drop), {"weight": 0}
    for item in data.prefetch(2):
        update(data, item, state)
    assert state["weight"] == 1442
    path = tmp_path / "snapshot"
    data.save(path, state)
    again, model = Loader.resume(path)
    assert again.prefetch(1) == [following]
    update(again, following, model)
    assert model["weight"] == weight


def test_failed_replacement_preserves_both_parts(tmp_path, monkeypatch):
    data, state = Loader(ORDERS, 2), {"weight": 0}
    first, second = data.prefetch(2)
    update(data, first, state)
    path = tmp_path / "snapshot"
    data.save(path, state)
    update(data, second, state)

    def fail(src, dst):
        raise OSError("injected failure")

    monkeypatch.setattr("solution.os.replace", fail)
    with pytest.raises(OSError):
        data.save(path, state)
    assert list(tmp_path.iterdir()) == [path]
    again, model = Loader.resume(path)
    assert again.prefetch(1) == [second]
    assert model == {"weight": 29}
