import torch
import pytest
from solution import *

def test_zero_text_and_image_slot_outside_vocab():
    model = create_interleaved_processor(8,6,5,2,300)
    ids = torch.tensor([[0,300,0],[0,0,0]])
    x,mask = model(ids,[[torch.randn(3,16,16)],[]],torch.tensor([[1,1,0],[0,0,0]]))
    assert mask.tolist()==[[1,1,1],[0,0,0]]
    assert torch.equal(x[0,0],model.text_embedding.weight[0])
    assert torch.equal(x[1],torch.zeros_like(x[1]))

def test_padding_precedes_counting_markers():
    model=create_interleaved_processor(8,6,5,2,300)
    x,mask=model(torch.tensor([[1,300,2]]),[[]],torch.tensor([[1,0,1]]))
    assert mask.sum()==2
