import pytest
import torch
from solution import CrossAdapter


def test_dtype_checks_even_for_empty_rows():
    block = CrossAdapter(1,2)
    x = torch.ones(1,1,1)
    y = torch.ones(1,1,2)
    mask = torch.zeros(1,1,dtype=torch.bool)
    for args in [(x.double(),y,mask),(x,y.long(),mask),(x,y,mask.float())]:
        with pytest.raises(ValueError):
            block(*args)
