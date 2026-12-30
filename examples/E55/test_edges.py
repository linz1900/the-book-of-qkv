import random
import pytest
import solution


def test_parent_sync_failure_does_not_unpublish(tmp_path, monkeypatch):
    rng = random.Random(3)
    old = solution.save(tmp_path, 7, {"step": 7, "w": .5}, rng, 14)
    real_sync = solution.sync_dir

    def sync(path):
        if path == tmp_path:
            raise OSError("parent sync failed")
        real_sync(path)

    monkeypatch.setattr(solution, "sync_dir", sync)
    with pytest.raises(OSError, match="parent sync failed"):
        solution.save(tmp_path, 8, {"step": 8, "w": .4}, rng, 16)
    with pytest.raises(FileExistsError):
        solution.save(tmp_path, 8, {"step": 8, "w": .9}, rng, 16)
    for path, w, cursor in [(old, .5, 14), (tmp_path / "step-8", .4, 16)]:
        state, _, pos = solution.read(path)
        assert (state["w"], pos) == (w, cursor)
