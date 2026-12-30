from solution import Mixer
import pytest

def test_invalid_draw_has_no_effect():
    m=Mixer({'a':[1]},{0:{'a':1}})
    s=m.snapshot()
    for u in (10**400,float('nan'),float('inf'),1.0,True):
        with pytest.raises(ValueError):m.draw(u)
        assert s==m.snapshot()
    with pytest.raises(ValueError):m.restore((False,s[1],s[2]))
    assert m.draw(0)==('a',1)
