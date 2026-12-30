import torch
import pytest
from solution import *

def test_initial_lora_gradients():
    layer=LoRAAdapter(3,4,rank=2)
    with torch.no_grad():
        layer.lora_A.fill_(1.)
    z=layer(torch.ones(1,3))
    assert (z==0).all()
    z.sum().backward()
    assert (layer.lora_A.grad==0).all()
    assert (layer.lora_B.grad!=0).all()
