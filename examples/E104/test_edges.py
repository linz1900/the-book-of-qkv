import numpy as np
from solution import sample_frames


def test_tie_at_cutoff_takes_earlier_post_change_frame():
    frames = np.array([0, 4, 4, 8, 8, 17], dtype=np.uint8)[:, None]
    chosen, ids, valid = sample_frames(frames, 3, "scene")
    assert ids.tolist() == [0, 1, 5]
    assert valid.all() and chosen.flatten().tolist() == [0, 4, 17]
    assert sample_frames(frames, 1, "scene")[1].tolist() == [0]
    assert sample_frames(frames, 1, "uniform")[1].tolist() == [2]
