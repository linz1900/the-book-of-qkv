"""E104 · 固定长度抽帧 / Uniform, random and scene-aware frame sampling."""
import random
import numpy as np


def sample_frames(frames, k, mode="uniform", seed=0):
    """Accept [T,...] numeric frames. Return frames, indices and real-frame mask.

    填充位置用零画面，下标 -1 仅作标记。Never index the video with padding -1.
    """
    x = np.asarray(frames)
    if x.ndim < 2 or any(d == 0 for d in x.shape[1:]):
        raise ValueError("expected frames [T,...] with positive feature sizes")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if mode not in ("uniform", "random", "scene"):
        raise ValueError("unknown sampling mode")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("expected finite real frame data")
    n, count = len(x), min(len(x), k)
    if not count:
        ids = []
    elif mode == "uniform":
        ids = ([(n-1)//2] if count == 1 else
               [i*(n-1)//(count-1) for i in range(count)])
    elif mode == "random":
        ids = sorted(random.Random(seed).sample(range(n), count))
    else:
        # Keep frame zero plus frames after the largest mean changes.
        if x.dtype.kind in "iu" and x.dtype.itemsize == 8:
            # Exact integer differences avoid losing unit changes near 2**63.
            # Every frame has the same size, so rank sums rather than means.
            flat = x.reshape(n, -1)
            def change(i):
                return sum(abs(int(a)-int(b)) for a,b in zip(flat[i],flat[i-1]))
            cuts = sorted(range(1,n),key=change,reverse=True)[:count-1]
        else:
            with np.errstate(over="raise",invalid="raise"):
                flat = x.astype(np.float64).reshape(n, -1)
                changes = np.abs(np.diff(flat, axis=0)).mean(axis=1)
            cuts = (np.argsort(-changes, kind="stable")[:count-1] + 1).tolist()
        ids = [0, *sorted(cuts)]
    selected = np.zeros((k, *x.shape[1:]), dtype=x.dtype)
    if count:
        selected[:count] = x[ids]
    indices = np.full(k, -1, dtype=np.int64)
    indices[:count] = ids
    return selected, indices, indices >= 0


if __name__ == "__main__":
    x = np.arange(11)[:, None]
    assert sample_frames(x, 4)[1].tolist() == [0, 3, 6, 10]
    assert sample_frames(x[:8], 1)[1].tolist() == [3]
    for mode in ("uniform", "random", "scene"):
        a = sample_frames(x, 4, mode, seed=47)[1]
        b = sample_frames(x, 4, mode, seed=47)[1]
        assert np.array_equal(a, b) and np.all(np.diff(a) > 0)
        assert not sample_frames(x[:0], 3, mode)[2].any()
        assert sample_frames(x[:1], 2, mode)[1].tolist() == [0, -1]
    _, ids, mask = sample_frames(x[:2], 5)
    assert ids.tolist() == [0, 1, -1, -1, -1]
    assert mask.tolist() == [True, True, False, False, False]
    scene = np.array([[0], [0], [255], [250], [0]], dtype=np.uint8)
    assert sample_frames(scene, 3, "scene")[1].tolist() == [0, 2, 4]
    try:
        sample_frames(x, 0)
    except ValueError:
        print(ids.tolist(), mask.tolist())
    else:
        raise AssertionError("nonpositive k accepted")
