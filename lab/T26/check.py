from math import exp,log1p,isclose
def loss(m,b):
    return log1p(exp(-b*m))
for b in [.1,1,5]:
    g=-b/(1+exp(2*b))
    assert isclose(g,(loss(2+1e-5,b)-loss(2-1e-5,b))/2e-5,abs_tol=1e-8)
    print(b,g)
print(loss(1,.5),1/(1+exp(-.4)))
