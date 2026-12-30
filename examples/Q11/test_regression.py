import pytest, torch
from types import SimpleNamespace
from solution import AdvancedGenerator, GenerationConfig

class TinyModel:
    config = SimpleNamespace(vocab_size=6)
    def __call__(self, x):
        assert x.ndim == 2
        z=torch.full((*x.shape,6),-20.)
        z[:,:,4 if x.shape[1] == 3 else 2]=20.
        return SimpleNamespace(logits=z)

@pytest.mark.parametrize("strategy",["greedy","top_k","top_p"])
@pytest.mark.parametrize("stream",[True,False])
def test_real_call_protocol_and_shape(strategy,stream):
    g=AdvancedGenerator(TinyModel(),None)
    cfg=GenerationConfig(strategy=strategy,stream=stream,top_k=1,top_p=.8,max_length=4)
    assert list(g.generate([0,0,1],cfg))==[4]

def test_beams_keep_their_parent():
    class Branch(TinyModel):
        def __call__(self,x):
            z=torch.full((*x.shape,6),-torch.inf)
            if x.size(1)==1:
                z[:,-1,3:5]=torch.tensor([1.,.9])
            elif x.size(1)==2:
                z[0,-1,:]=0.
                z[1,-1,5]=3.
            else:
                assert x[0].tolist()==[1,4,5]
                z[:,-1,2]=1.
            return SimpleNamespace(logits=z)
    g=AdvancedGenerator(Branch(),None)
    assert list(g.generate([1],strategy="beam",num_beams=2,max_length=3))[:2]==[4,5]

def test_stream_hides_whole_stop():
    class Repeat(TinyModel):
        def __call__(self,x):
            z=torch.full((*x.shape,6),-20.)
            z[:,:,{1:3,2:4,3:5}[x.shape[1]]]=20.
            return SimpleNamespace(logits=z)
    t=SimpleNamespace(encode=lambda s,**kw:[4,5])
    g=AdvancedGenerator(Repeat(),t)
    assert list(g.generate([1],strategy="greedy",stop_sequences=["STOP"],max_length=4))==[3]
    assert list(g.generate([1],strategy="greedy",stop_sequences=["STOP"],max_length=2))==[3,4]


class ScriptedModel:
    """Map an exact history to logits and record each real forward pass."""
    def __init__(self, predict):
        self.predict = predict
        self.calls = []

    def __call__(self, ids):
        self.calls.append(ids.tolist())
        logits = torch.full((*ids.shape, 8), -torch.inf)
        for i, history in enumerate(ids.tolist()):
            for token, score in self.predict(tuple(history)).items():
                logits[i, -1, token] = score
        return SimpleNamespace(logits=logits)


def test_beam_stream_releases_only_after_parents_agree():
    # The first two paths disagree. The best two children both descend from 3.
    scores = {(1,): {3: 1., 4: .9},
              (1, 3): {5: 1., 6: .95},
              (1, 4): {j: 0. for j in range(3, 8)}}
    model = ScriptedModel(lambda history: scores.get(history, {2: 0.}))
    g = AdvancedGenerator(model, None)
    options = dict(strategy="beam", num_beams=2, max_length=8)
    stream = g.generate([1], **options)
    assert model.calls == []
    assert next(stream) == 3
    assert model.calls == [[[1]], [[1, 3], [1, 4]]]
    assert list(stream) == [5]
    assert model.calls[-1] == [[1, 3, 5], [1, 3, 6]]
    assert g.generate([1], stream=False, **options) == [3, 5]


def test_completed_beam_can_still_win():
    # After two steps the only live beam starts with 4, but [3, EOS] wins.
    scores = {(1,): {3: .9, 4: 1.}, (1, 3): {2: 0.}, (1, 4): {5: 0.}}
    model = ScriptedModel(lambda h: scores.get(h, {i: 0. for i in range(8)}))
    stream = AdvancedGenerator(model, None).generate(
        [1], strategy="beam", num_beams=2, max_length=5)
    assert list(stream) == [3]
    assert len(model.calls) == 3


@pytest.mark.parametrize("strategy", ["greedy", "top_k", "top_p", "beam"])
def test_batch_stream_is_lazy_and_drops_finished_rows(strategy):
    def predict(h):
        return {2 if h[0] == 1 and len(h) == 2 else h[0] + 3: 0.}
    model = ScriptedModel(predict)
    seen = []
    cfg = GenerationConfig(strategy=strategy, num_beams=2, max_length=8, stream=False)
    stream = AdvancedGenerator(model, None).generate_batch(
        [[1], [3]], cfg, stream=True, callback=lambda i, t: seen.append((i, t)))
    assert model.calls == [] and not cfg.stream
    assert next(stream) == [4, 6]
    assert model.calls == [[[1], [3]]]
    assert seen == [(0, 4), (1, 6)]
    assert next(stream) == [None, 6]
    assert next(stream) == [None, 6]
    assert model.calls[-1] == [[3, 6, 6]]
    stream.close()
    assert list(stream) == [] and len(model.calls) == 3
    assert seen == [(0, 4), (1, 6), (1, 6), (1, 6)]


def test_batch_beam_can_wait_without_blocking_another_row():
    scores = {(1,): {3: 1., 4: .9}, (7,): {6: 0.}}
    model = ScriptedModel(lambda h: scores.get(h, {2: 0.}))
    g = AdvancedGenerator(model, None)
    options = dict(strategy="beam", num_beams=2, max_length=6)
    stream = g.generate_batch([[1], [7]], **options)
    assert next(stream) == [None, 6]
    assert model.calls == [[[1], [7]]]
    assert list(stream) == [[3, None]]
    assert model.calls[-1] == [[1, 3], [1, 4], [7, 6]]
    assert g.generate_batch([[1], [7]], stream=False, **options) == [[3], [6]]


@pytest.mark.parametrize("strategy", ["greedy", "beam", "top_k", "top_p"])
def test_stop_overlap_flush_and_length_buckets(strategy):
    stops = {"long": [3, 4, 5], "short": [4, 6]}
    tokenizer = SimpleNamespace(encode=lambda s, **kw: stops[s])
    scores = {(1,): {3: 0.}, (1, 3): {4: 0.}, (1, 3, 4): {6: 0.},
              (7, 7): {5: 0.}, (7, 7, 5): {2: 0.}}
    model = ScriptedModel(scores.__getitem__)
    g = AdvancedGenerator(model, tokenizer)
    options = dict(strategy=strategy, num_beams=2, stop_sequences=list(stops))
    stream = g.generate_batch([[1], [7, 7]], max_length=5, **options)
    assert next(stream) == [None, 5]
    assert model.calls == [[[1]], [[7, 7]]]
    assert list(stream) == [[3, None]]
    assert len(model.calls) == 5
    assert list(g.generate([1], max_length=2, **options)) == [3, 4]
    assert g.generate([1], max_length=5, stream=False, **options) == [3]
    assert list(g.generate_batch([], **options)) == []


@pytest.mark.parametrize("strategy", ["greedy", "beam", "top_k", "top_p"])
def test_stop_ending_in_eos_has_priority(strategy):
    model = ScriptedModel(lambda history: {1 if len(history) == 1 else 2: 0.})
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2])
    stream = AdvancedGenerator(model, tok).generate(
        [3], strategy=strategy, stop_sequences=["STOP"], eos_token_id=2, max_length=3)
    assert list(stream) == []
