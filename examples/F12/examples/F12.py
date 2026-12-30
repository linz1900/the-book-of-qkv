from statistics import mean, pstdev
def transform(values):
    train = values[:3]
    mu, sd = mean(train), pstdev(train)
    return mu, (values[3]-mu)/(sd or 1)

a = transform([1,2,3,100])
b = transform([1,2,3,10])
assert a[0] == b[0] == 2
assert abs(a[1]/b[1] - 98/8) < 1e-10
print(a, b)
