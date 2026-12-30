import pytest
from solution import example_decoder, load_clip


@pytest.mark.parametrize("policy", ["skip", "replace"])
def test_middle_frame_timeout_and_short_return(policy):
    results = []
    for middle, cause in (("hang", "timeout"), (b"X", "wrong_size")):
        rows = [bytes(2), middle, bytes([3, 4])]
        frames, counts = load_clip(example_decoder, rows, 3, 2, policy, timeout=3.)
        assert dict(counts) == {"ok": 2, cause: 1}
        assert frames[0].pixels == bytes(2) and frames[0].valid
        assert frames[-1].pixels == bytes([3, 4]) and frames[-1].valid
        if policy == "skip":
            assert [f.index for f in frames] == [0, 2]
        else:
            assert [f.valid for f in frames] == [True, False, True]
            assert frames[1].pixels == bytes(2) and frames[1].index == 1
        results.append(frames)
    assert results[0] == results[1]


def test_late_frame_has_legal_payload(monkeypatch):
    from solution import example_decoder
    delays = []
    monkeypatch.setattr("solution.time.sleep", delays.append)
    assert example_decoder(["hang"], 0) == bytes([1, 2])
    assert delays == [30]
