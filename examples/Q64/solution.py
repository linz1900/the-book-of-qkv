"""损坏媒体和缺帧的限时处理。Bounded video decoding with skip or replacement.
The decoder receives a clip and frame index and returns fixed-size raw bytes.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Callable
import time


@dataclass
class Frame:
    index: int
    pixels: bytes
    valid: bool


def _worker(channel, decode, clip, index, nbytes):
    # One writer. Publish the status byte only after the whole frame is ready.
    try:
        data = decode(clip, index)
        if data is None:
            channel[0] = 1
        elif not isinstance(data, bytes) or len(data) != nbytes:
            channel[0] = 2
        else:
            memoryview(channel).cast("B")[1:] = data
            channel[0] = 4
    except Exception:
        channel[0] = 3


def fetch(decode: Callable, clip, index: int, nbytes: int, timeout: float):
    """Budget applies after spawn. Cleanup and copying are separate costs."""
    if type(nbytes) is not int or nbytes <= 0 or not 0 < timeout < float("inf"):
        raise ValueError("expected positive byte count and finite timeout")
    ctx = get_context("spawn")
    channel = ctx.RawArray("B", nbytes + 1)
    child = ctx.Process(target=_worker, args=(channel, decode, clip, index, nbytes))
    child.start()
    try:
        # An IPC pipe can become readable before the last byte has arrived.
        # Wait for process exit, never block on an incomplete framed message.
        child.join(timeout)
        if child.is_alive():
            return "timeout", b""
        if child.exitcode != 0:
            return "worker_exit", b""
        status = ("worker_exit", "missing", "wrong_size", "decode_error", "ok")
        reason = status[channel[0]]
        if reason != "ok":
            return reason, b""
        return reason, bytes(memoryview(channel).cast("B")[1:])
    finally:
        if child.is_alive():
            child.terminate()
            child.join(.25)
        if child.is_alive():
            child.kill()
            child.join(.25)
        if not child.is_alive():
            child.close()


def load_clip(decode: Callable, clip, total: int, nbytes: int,
              policy: str = "replace", timeout: float = 3.) -> tuple[list[Frame], Counter]:
    """总帧数有上限，不无限重试。Each index is attempted exactly once."""
    if (type(total) is not int or total < 0 or type(nbytes) is not int
            or nbytes <= 0 or not 0 < timeout < float("inf")):
        raise ValueError("check frame count, byte width and timeout")
    if policy not in {"skip", "replace"}:
        raise ValueError("use skip or replace")
    frames, counts = [], Counter()
    for i in range(total):
        reason, pixels = fetch(decode, clip, i, nbytes, timeout)
        counts[reason] += 1
        if reason == "ok":
            frames.append(Frame(i, pixels, True))
        elif policy == "replace":
            frames.append(Frame(i, bytes(nbytes), False))
    # Empty or all-invalid clips must be skipped before mean loss.
    return frames, counts


def example_decoder(rows, index):
    """Small fixture. Substitute a video reader returning one raw frame."""
    value = rows[index]
    if value == "hang":
        time.sleep(30)
        return bytes([1, 2])
    return value if not isinstance(value, str) else bytes(map(int, value.split(",")))


if __name__ == "__main__":
    samples = ["0,0", "bad", None, "1,2,3", "1,2", "256,0", "1"]
    frames, counts = load_clip(example_decoder, samples, len(samples), 2)
    assert [f.valid for f in frames] == [True, False, False, False, True, False, False]
    assert frames[0].pixels == frames[1].pixels == bytes(2)
    assert counts == Counter(ok=2, missing=1, decode_error=2, wrong_size=2)
    error_rate = 1 - counts["ok"]/len(samples)
    assert error_rate == 5/7
    kept, _ = load_clip(example_decoder, samples, len(samples), 2, policy="skip")
    assert [f.index for f in kept] == [0,4]
    start = time.monotonic()
    frames, errors = load_clip(example_decoder, ["hang", "3,4"], 2, 2, timeout=2.)
    assert errors["timeout"] == 1 and frames[1].pixels == bytes([3,4])
    assert time.monotonic() - start < 10
    print(dict(counts), error_rate, dict(errors))
