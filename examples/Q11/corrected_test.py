import torch
from types import SimpleNamespace
from solution import AdvancedGenerator, GenerationConfig

def test_greedy_stops_at_eos():
    class Emit:
        def __init__(self):
            self.calls=0
        def __call__(self,x):
            self.calls+=1
            z=torch.full((*x.shape,100),-10.)
            z[:,-1,42 if self.calls==1 else 2]=10.
            return SimpleNamespace(logits=z)
    model=Emit()
    config = GenerationConfig(strategy="greedy", stream=False, eos_token_id=2, max_length=10)
    output = AdvancedGenerator(model, None).generate(torch.tensor([[1, 2, 3]]), config)
    assert output==[42] and model.calls==2
