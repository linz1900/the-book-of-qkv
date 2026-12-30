import numpy as np
x=np.array([1.,2.,3.,100.,4.,5.,6.])
def above(x,t,all_days):
    a=x if all_days else x[:t]
    return (x[t]-a.mean())/a.std()>1
for t in range(3,6):
    print(t+1,above(x,t,False),above(x,t,True),x[t+1]>x[t])
for late in [100,10]:
    y=x.copy()
    y[3]=late
    assert y[:3].mean()==2
    print('training boundary',y[:3].mean()+y[:3].std(), 'four days', y[:4].mean()+y[:4].std())
