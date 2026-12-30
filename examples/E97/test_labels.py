import pytest
import torch
from solution import FusedDecoder


def test_label_range_before_shift_and_image_dtype():
    model = FusedDecoder()
    ids = torch.tensor([1,2])
    for values in [[1,20],[20,2],[-1,2],[1,-101]]:
        with pytest.raises(ValueError):
            model(ids,labels=torch.tensor(values))
    ids = torch.tensor([1,-1])
    image = torch.ones(3,2,4)
    with pytest.raises(ValueError):
        model(ids,image.double())
    _,labels,_,loss = model(ids,image,torch.tensor([1,20]))
    assert labels.tolist() == [1,-100,-100] and loss.item() == 0
    assert loss.requires_grad
