import os
import time
import pytest
import solution


def abort(frame, index):
    os._exit(7)


def hang_mid_copy(channel, decode, clip, index, nbytes):
    channel[1] = 65
    time.sleep(30)


def normal(frame, index):
    return frame


def test_timeout_during_partial_write(monkeypatch):
    monkeypatch.setattr(solution, "_worker", hang_mid_copy)
    start = time.monotonic()
    assert solution.fetch(normal, b"abc", 0, 3, 1.0) == ("timeout", b"")
    assert time.monotonic() - start < 8


def test_exit_and_large_frame():
    assert solution.fetch(abort, b"", 0, 4, 4.) == ("worker_exit", b"")
    pixels = b"az" * 300000
    assert solution.fetch(normal, pixels, 0, len(pixels), 6.) == ("ok", pixels)


@pytest.mark.parametrize("bad", [-1., float('nan'), float('inf')])
def test_invalid_deadline(bad):
    with pytest.raises(ValueError):
        solution.fetch(normal, b"abc", 0, 3, bad)
