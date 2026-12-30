from math import log,exp
def loss(d,f):
    p=1/(1+exp(-d))
    return -f*log(p)-(1-f)*log(1-p)
for f in (.1,.4):
    d=1.6
    for i in range(9):
        p=1/(1+exp(-d))
        if i in (0,8):
            print(f,i,p,loss(d,.9),loss(d,.2))
        d-=.8*(p-f)
    assert loss(d,.9)>loss(1.6,.9)
