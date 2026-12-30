import pytest
from solution import AdvancedGenerator
from test_regression import ScriptedModel


@pytest.mark.parametrize("strategy", ["beam", "greedy", "top_k", "top_p"])
def test_minimum_forbids_the_only_candidate(strategy):
    opts = dict(strategy=strategy, min_length=1, num_beams=12, max_length=2, stream=False)
    gen = AdvancedGenerator(ScriptedModel(lambda h: {2: 0.}), None)
    with pytest.raises(ValueError, match="no finite"):
        gen.generate([1], **opts)
    gen = AdvancedGenerator(ScriptedModel(lambda h: {2: 0., 5: -1.} if len(h) == 1 else {2: 0.}), None)
    assert gen.generate([1], **opts) == [5]


def test_penalty_on_negative_scores():
    gen = AdvancedGenerator(ScriptedModel(lambda h: {5: -2., 6: -3.}), None)
    opts = dict(max_length=1, stream=False, repetition_penalty=2.)
    assert gen.generate([5], **opts) == [6]
    assert gen.generate([1], **opts) == [5]
