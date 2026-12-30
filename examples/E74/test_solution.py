import pytest
from solution import Cache

def test_distinct_rows():
    c = Cache("AB", 2)
    c.append("A", [(1,10),(3,30)])
    c.append("B", [(2,20),(4,40)])
    c.append("A", [(5,50),(6,60)])
    for bad in (-1, 3, True):
        with pytest.raises(ValueError):
            c.truncate("A",bad)
    with pytest.raises(ValueError):
        c.reorder([1,1])
    with pytest.raises(ValueError):
        c.append("B", [(7,70)])
    c.truncate("A",1)
    assert c.reorder([1,0]) == (["B","A"], [[[(2,20)],[(1,10)]],[[(4,40)],[(3,30)]]])
    c.truncate("A",0)
    assert all(layer[1] == [] for layer in c.layers)
