from math import exp,log
for fallback in (False,True):
    used=[0,0]
    refused=lost=0
    for i in [0,0,0,0,1]:
        for j in ([i,1-i] if fallback else [i]):
            if used[j]<2:
                used[j]+=1
                break
            refused+=1
        else:
            lost+=1
    print(fallback,used,refused,lost)
    assert (refused,lost)==((4,1) if fallback else (2,2))
# Two experts, only the first logit d is variable. The second remains zero.
d=[2,2,log(51/49),log(51/49)]
p=[1/(1+exp(-x)) for x in d]
updated=[x-.5*s*(1-s) for x,s in zip(d,p)]
print(d,updated)
assert [x>0 for x in updated]==[True,True,False,False]
