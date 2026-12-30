from math import exp, log
z = [0., log(2.), 0.]
m = max(z)
s = [v-m for v in z]
total = sum(exp(v) for v in s)
p = [exp(v)/total for v in s]
loss = log(total)-s[1]
g = [v-(i==1) for i,v in enumerate(p)]
assert abs(loss-log(2)) < 1e-12 and abs(sum(g))<1e-12
print(p, loss, g)
assert g == [0.25, -0.5, 0.25]
