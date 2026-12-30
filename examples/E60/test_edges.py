from solution import DynamicBatcher, AdaptiveDynamicBatcher, calculate_padding_ratio


def test_threshold_and_duplicate_slots(monkeypatch):
    prompts = ["abcdefgh!", "abc", "wxyz", "abc", "defg"]
    for batcher, expected, ratio in [
        (DynamicBatcher(4, 8), [4, 1], 2/22),
        (AdaptiveDynamicBatcher(4, 8, 8), [2, 2, 1], 0.)
    ]:
        seen = []
        forward = batcher.mock_llm_forward

        def record(rows):
            seen.append(len(rows))
            return forward(rows)

        monkeypatch.setattr(batcher, "mock_llm_forward", record)
        assert batcher.process_batch(prompts) == ["hgfedcba", "cba", "zyxw", "cba", "gfed"]
        assert seen == expected
        assert calculate_padding_ratio(prompts, batcher) == ratio
