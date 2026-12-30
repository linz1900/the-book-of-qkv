import torch
from solution import initialize_new_embeddings

def test_match_the_actual_reference_distribution():
    torch.manual_seed(42)
    layer=torch.nn.Embedding(2048+64,4)
    with torch.no_grad():
        layer.weight[:64].normal_(0,0.02)
    base=layer.weight[:64].detach().clone()
    initialize_new_embeddings(layer,64,2112)
    new=layer.weight[64:].detach()
    torch.testing.assert_close(layer.weight[:64],base)
    # No arbitrary variance floor. Check each column against the input data.
    assert ((new.mean(0)-base.mean(0)).abs()<=0.12*base.std(0)).all()
    torch.testing.assert_close(new.std(0),base.std(0),rtol=.1,atol=0)
