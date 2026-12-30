rows = [(0,0,0), (0,1,1), (1,0,1), (1,1,0)]
w = [[.7,-.7], [-.7,.7]]
b, v, c, lr = [-.1,-.1], [.5,.5], 0., .05
def forward(x, y):
    h = [max(0., a*x+d*y+t) for (a,d), t in zip(w,b)]
    return h, sum(u*r for u,r in zip(v,h)) + c

for epoch in range(300):
    for x, y, target in rows:
        h, pred = forward(x,y)
        e = pred-target
        for i in range(2):
            g = e*v[i]*(h[i]>0)
            w[i][0] -= lr*g*x
            w[i][1] -= lr*g*y
            b[i] -= lr*g
            v[i] -= lr*e*h[i]
        c -= lr*e
for x,y,t in rows:
    p = forward(x,y)[1]
    print(x, y, round(p,4))
    assert abs(p-t)<0.01
