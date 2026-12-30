import pytest
import numpy as np
from solution import reconstruct,assemble

patches=np.repeat(np.array([[1.],[3.],[5.],[7.]]),256,axis=1)
x=assemble(patches,32,32)
def enc(data,ids):
    np.testing.assert_array_equal(data,patches[ids])
    return data
def dec(z,rc,mask):
    return np.where(mask[:,None],(1+rc[:,0:1]+rc[:,1:2]),z)
def test_inversion():
    p=[2,0,3,1]
    y,m,l=reconstruct(x,.5,enc,dec,order=p)
    assert list(m)==[False,True,False,True]
    assert list(y[:,0])==[1,2,5,3] and l==8.5
    assert reconstruct(x,.5,enc,lambda z,r,m:dec(z,r,m)+999*(~m[:,None]),order=p)[2]==l
    assert np.array_equal(reconstruct(x,0,enc,dec)[0],patches)
    assert reconstruct(x,0,enc,dec)[2]==0.
    assert reconstruct(x,1,enc,dec)[1].all()
    np.testing.assert_array_equal(reconstruct(x,.5,enc,dec,seed=7)[1],reconstruct(x,.5,enc,dec,seed=7)[1])
@pytest.mark.parametrize('p',[[0,0,1,2],[1,2,3,4],[2,1],[0.,1.,2.,3.]])
def test_permutation(p):
    with pytest.raises(ValueError):reconstruct(x,.5,enc,dec,order=p)
def test_invalid():
    with pytest.raises(ValueError):reconstruct(x[1:],.5,enc,dec)
    with pytest.raises(ValueError):reconstruct(x,-.1,enc,dec)
    with pytest.raises(ValueError):reconstruct(x,.5,enc,lambda *a:np.zeros(1))
@pytest.mark.parametrize('bad', [True, '0.5', float('nan')])
def test_ratio_type(bad):
    with pytest.raises(ValueError): reconstruct(x,bad,enc,dec)

def test_loss_overflow():
    with pytest.raises(ValueError,match='overflow'):
        reconstruct(np.full((16,16,1),1.e200),1,lambda p,ids:p,lambda z,rc,m:np.zeros_like(z))
