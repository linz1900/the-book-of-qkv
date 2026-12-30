from math import exp, tanh, erf, sqrt
import numpy as np

def mean(xs):
    return sum(xs) / len(xs) if xs else None

def price(x,w,b):
    if len(x)!=len(w):
        raise ValueError("feature count")
    return b+sum(a*c for a,c in zip(x,w))

assert [mean(x) for x in ([2,4,9],[-4,4],[],[1,2])] == [5,0,None,1.5]
assert price([2,3],[4,1],2)==13
X=np.array([[2,3],[1,0]])
Y=X@np.array([[4,1],[2,2]]).T+[2,0]
assert Y.tolist()==[[13,10],[6,2]]
e=np.array([5,1])-3
assert (e.mean(),np.abs(e).mean(),(e**2).mean())==(0,2,4)
loss=lambda w:(2*w-5)**2/2
assert np.isclose(loss(1-.1*(-6)),1.62)
X=np.array([[0,0],[0,1],[1,0],[1,1]])
A=np.array([[1,-1],[-1,1]])
u=np.array([2,-1])
assert np.array_equal((X@A+[1,2])@u+3,X@(A@u)+np.array([1,2])@u+3)
assert np.maximum(X@A,0).sum(1).tolist()==[0,1,1,0]
x=np.array([[1,2],[2,2]])
M=x@np.ones((2,2))+[-5,1]>0
assert (M.T@x).tolist()==[[0,0],[3,4]]
for z in [-4,-1,0,1,4]:
    s=1/(1+exp(-z))
    print(z, s*(1-s),1-tanh(z)**2,z*(1+erf(z/sqrt(2)))/2,z*s)
