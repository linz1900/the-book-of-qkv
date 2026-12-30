from solution import pack_videos


def test_same_tokens_different_video_boundaries():
    together, = pack_videos([[[7], [8]]], 5)
    apart, = pack_videos([[[7]], [[8]]], 5)
    assert together.tokens == apart.tokens == [7, -1, 8, -1, 0]
    assert together.visibility(True)[2] == [True, True, True, False, False]
    assert apart.visibility(True)[2] == [False, False, True, False, False]
    split = pack_videos([[[7], [8]]], 3)
    assert [p.tokens for p in split] == [[7, -1, 0], [8, -1, 0]]
    assert [sum(p.valid) for p in split] == [2, 2]
