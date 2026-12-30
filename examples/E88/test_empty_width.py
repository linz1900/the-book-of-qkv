import torch,pytest
from solution import CrossModalRetrieval, cross_modal_retrieval_loss
@pytest.mark.parametrize("shape",[(2,0),(),(0,2)])
def test_shape(shape):
    x=torch.zeros(shape)
    m=CrossModalRetrieval(torch.nn.Identity(),torch.nn.Identity())
    for run in (m.compute_retrieval_loss, cross_modal_retrieval_loss):
        with pytest.raises(ValueError):
            run(x,x)
