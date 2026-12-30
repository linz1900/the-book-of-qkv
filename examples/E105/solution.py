"""E105 · 视频装包 / Frame-preserving packing with segment isolation."""
from dataclasses import dataclass


@dataclass
class Pack:
    tokens: list[int]
    video: list[int]
    frame: list[int]
    valid: list[bool]

    def visibility(self, causal=False):
        """Optional dense reference mask. True means the key is readable."""
        return [[ok and self.valid[j] and self.video[i] == self.video[j]
                 and (not causal or j <= i) for j in range(len(self.tokens))]
                for i, ok in enumerate(self.valid)]


def pack_videos(videos, max_tokens, end=-1, pad=0):
    """videos[video_id][frame_id] is a list of token IDs.

    一帧不可拆分，同一视频允许跨包。No cross-pack context is carried.
    """
    if (type(max_tokens) is not int or max_tokens <= 0
            or type(end) is not int or type(pad) is not int or pad == end):
        raise ValueError("positive capacity and distinct end/pad required")

    def finish(items):
        n = len(items)
        spare = max_tokens - n
        tokens, sources, frames = map(list, zip(*items))
        return Pack(tokens + [pad]*spare,
                    sources + [-1]*spare,
                    frames + [-1]*spare,
                    [True]*n + [False]*spare)

    packs, current = [], []
    for vid, frames in enumerate(videos):
        for fid, frame in enumerate(frames):
            if any(type(t) is not int or t == end for t in frame):
                raise ValueError("invalid token or reserved frame marker")
            size = len(frame) + 1
            if size > max_tokens:
                raise ValueError(f"frame {vid}/{fid} cannot fit in an empty pack")
            if len(current) + size > max_tokens:
                packs.append(finish(current))
                current = []
            current.extend((token, vid, fid) for token in [*frame, end])
    if current:
        packs.append(finish(current))
    return packs


if __name__ == "__main__":
    packs = pack_videos([[[1, 2]], [[3], [4, 5]]], 5)
    a, b = packs
    assert [sum(p.valid) for p in packs] == [5, 3]
    assert a.tokens == [1, 2, -1, 3, -1] and a.video == [0, 0, 0, 1, 1]
    assert b.frame == [1, 1, 1, -1, -1]
    assert b.valid == [True, True, True, False, False]
    assert a.visibility()[0] == [True, True, True, False, False]
    assert a.visibility(causal=True)[3] == [False, False, False, True, False]
    assert not any(b.visibility()[4])
    assert pack_videos([], 5) == []
    p = pack_videos([[], [[0]]], 2)[0]
    assert p.valid == [True, True] and p.video == [1, 1]
    try:
        pack_videos([[[1, 2]]], 2)
    except ValueError:
        print(a.tokens, b.tokens, b.valid)
    else:
        raise AssertionError("oversized frame accepted")
