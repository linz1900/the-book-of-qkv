import pytest,numpy as np
from solution import axial

def test_column():
    v=np.array([1,0,1,0,1,0],dtype=float).reshape(1,1,1,6)
    a,b=[axial(v,2*v,[[1,j]],(2,4)) for j in (2,3)]
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x[...,:2],y[...,:2])
        assert np.all(x[...,2:]!=y[...,2:])
    np.testing.assert_allclose(a[0].ravel(),[np.cos(1),np.sin(1),np.cos(2),np.sin(2),np.cos(.02),np.sin(.02)])
    np.testing.assert_allclose(a[1],2*a[0])
    np.testing.assert_allclose(np.linalg.norm(a[0]),np.linalg.norm(v))
    assert axial(v,v,[[1,2,3]])[0].shape==v.shape
@pytest.mark.parametrize('coords,widths',[([[1,2]],None),([[0,1]],(3,3)),([[0,-1]],(2,4)),([[1.,2.]],(2,4)),([[0,0],[0,1]],(2,4))])
def test_invalid(coords,widths):
    a=np.ones((1,1,1,6))
    with pytest.raises(ValueError):axial(a,a,coords,widths)
def test_empty():
    a=np.ones((1,1,0,8),np.float32)
    assert axial(a,a,np.empty((0,2),int))[0].shape==a.shape
def test_scalar_policy():
    a=np.ones((1,1,1,6))
    with pytest.raises(ValueError): axial(a,a,[[0,0]],widths=6)
    with pytest.raises(ValueError): axial(a,a,[[0,0]],widths=(2,4),base='x')
