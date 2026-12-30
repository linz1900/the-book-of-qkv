"""A self-overlapping stop string must never leak through the stream."""
from types import SimpleNamespace
from solution import AdvancedGenerator


def test_three_sevens():
    scores = {(1,):{7:0.}, (1,7):{7:0.}, (1,7,7):{7:0.}, (1,7,7,7):{8:0.}}
    # The shared script fixture has eight labels. Use a nine-label version here.
    import torch
    calls = []
    def scripted(ids):
        calls.append(ids.tolist())
        logits = torch.full((*ids.shape,9), -torch.inf)
        for i, row in enumerate(ids.tolist()):
            token = next(iter(scores[tuple(row)]))
            logits[i,-1,token] = 0.
        return SimpleNamespace(logits=logits)
    tokenizer = SimpleNamespace(encode=lambda s, **kw: [7,7,8])
    generator = AdvancedGenerator(scripted, tokenizer)
    stream = generator.generate([1], strategy="greedy", stop_sequences=["STOP"], max_length=4)
    assert next(stream) == 7
    assert len(calls) == 3
    assert list(stream) == []
    assert len(calls) == 4
