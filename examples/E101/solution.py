"""E101 · 多图边界 / Multi-image token stream with stable segment IDs."""
from dataclasses import dataclass


@dataclass
class ImageStream:
    tokens: list[int]
    segments: list[int]
    missing: list[bool]
    offsets: list[tuple[int, int]]

    def segment(self, i):
        if not 0 <= i < len(self.offsets):
            raise IndexError("unknown image")
        begin, end = self.offsets[i]
        return self.tokens[begin:end]


def join_images(images, begin=-1, end=-2, max_tokens=None):
    """A list of patch ID sequences, one per original image."""
    if type(begin) is not int or type(end) is not int or begin == end:
        raise ValueError("boundary IDs must be distinct integers")
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
        raise ValueError("expected nonnegative integer budget")
    out = ImageStream([], [], [], [])
    for index, patches in enumerate(images):
        if any(type(t) is not int or t in (begin, end) for t in patches):
            raise ValueError(f"image {index} contains invalid or reserved IDs")
        chunk = [begin, *patches, end]
        start = len(out.tokens)
        stop = start + len(chunk)
        if max_tokens is not None and stop > max_tokens:
            raise ValueError(f"image {index} exceeds remaining capacity")
        # 空图保留编号和边界。Empty images keep both markers.
        out.offsets.append((start, stop))
        out.missing.append(len(patches) == 0)
        out.tokens.extend(chunk)
        out.segments.extend([index] * len(chunk))
    return out


if __name__ == "__main__":
    sample = join_images([[4, 5], [], [9]])
    assert sample.segment(2) == [-1, 9, -2]
    assert sample.missing == [False, True, False]
    assert sample.segment(1) == [-1, -2]
    assert len(sample.tokens) == len(sample.segments) == 9
    repeat = join_images([[9], [9]], max_tokens=6)
    assert repeat.segments == [0, 0, 0, 1, 1, 1]
    assert repeat.segment(0) == repeat.segment(1)
    assert join_images([]).tokens == []
    for bad in ([[-1]], [[1, 2, 3]]):
        try:
            join_images(bad, max_tokens=4)
        except ValueError:
            continue
        raise AssertionError("bad image accepted")
    print(sample.tokens, sample.segments)
