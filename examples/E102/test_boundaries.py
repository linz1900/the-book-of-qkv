import pytest
import torch
from solution import *

def test_capacity_and_order():
    m = MultimodalTokenBudgetAllocator({"i":2,"t":2,"a":1}, 7, 1)
    assert m.allocate_budget({"i":3,"t":1,"a":9},{"i":8,"t":2,"a":0}) == {"i":5,"t":2}
    scores = {"a":0,"t":0,"i":0}
    assert m.allocate_budget(scores, {"t":8,"a":8,"i":8}) == {"i":3,"t":2,"a":2}
    assert m.allocate_budget(scores, {"i":2}) == {"i":2}
    assert m.allocate_budget({}, {"a":0}) == {}


def test_short_inputs_and_infeasible_minima():
    m = MultimodalTokenBudgetAllocator({"a":1,"b":2},4,3)
    with pytest.raises(ValueError):
        m.allocate_budget({"a":1,"b":1},{"a":3,"b":2})
    assert m.allocate_budget({"a":1,"b":1},{"a":3,"b":1}) == {"a":3,"b":1}
    assert m({"a":torch.empty(1,0,1)}) == {}


def test_no_sample_competes_with_another():
    m = MultimodalTokenBudgetAllocator({"a":1,"b":2},4,1)
    f = {"a":torch.randn(2,4,1),"b":torch.randn(2,3,2)}
    valid = {"a":torch.tensor([[True]*4,[False]*4])}
    first,second = m.forward_individual(f,valid)
    assert sum(x.size(1) for x in first.values()) == 4
    assert set(second) == {"b"}
    torch.testing.assert_close(second["b"],f["b"][1:])
    for k,v in m({k:x[:1] for k,x in f.items()}).items():
        torch.testing.assert_close(v,first[k])


@pytest.mark.parametrize("budget",list(range(12)))
def test_budget_invariants(budget):
    m = MultimodalTokenBudgetAllocator({"a":2,"b":2,"c":2},budget,0)
    counts = {"a":1,"b":2,"c":6}
    for scores in [{"a":100,"b":0,"c":1},{"a":0,"b":0,"c":0},
                   {"a":0.2,"b":0.35,"c":0.45}]:
        q=m.allocate_budget(scores,counts)
        assert sum(q.values())==min(budget,9)
        assert all(0<=q[k]<=counts[k] for k in q)
