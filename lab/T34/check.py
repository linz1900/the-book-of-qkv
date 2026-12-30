"""Synthetic audio clicks and video flashes. Timestamps in microseconds."""
from fractions import Fraction as F

def overlap(x,y):
    if any(a>=b for a,b in (x,y)):
        raise ValueError("nonpositive span")
    return max(0,min(x[1],y[1])-max(x[0],y[0]))

def support(index, start=0):
    if index<0: raise ValueError("negative index")
    left=start+index*160*F(1_000_000,16000)
    return left,left+400*F(1_000_000,16000)

frames=[(0,40000),(40000,80000),(80000,120000)]
def pair(shift,keep):
    window=support(3,shift)
    ms=[int(overlap(window,frames[i])/1000) for i in keep]
    return ms,25-sum(ms)
for arg,expected in [((0,[0,1,2]),([10,15,0],0)),((0,[0,2]),([10,0],15)),((10000,[0,1,2]),([0,25,0],0))]:
    row=pair(*arg)
    print(row)
    assert row==expected
assert overlap((0,1),(1,2))==0
assert support(0)==(0,25000)
video=bytearray(25*61)
audio=bytearray(16000*61)
for t in (0,30,60):
    video[25*t]=255
    for i in range(32): audio[16000*t+i]=255
def edges(signal,rate):
    return [F(1_000_000*i,rate) for i,x in enumerate(signal) if x and (i==0 or not signal[i-1])]
a,v=edges(audio,16000),edges(video,25)
assert a==v and len(a)==3
for slope in (F(1),F(1001,1000)):
    observed=[slope*t+40000 for t in a]
    lag=[x-y for x,y in zip(observed,v)]
    residual=[int((t-lag[0])/1000) for t in lag]
    print(float(slope),residual)
    assert residual==([0,0,0] if slope==1 else [0,30,60])
    fitted=(observed[-1]-observed[0])/(v[-1]-v[0])
    assert [(t-lag[0])/fitted for t in observed]==v
