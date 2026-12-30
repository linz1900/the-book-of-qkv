ids = [0, 1, 2, 3, 4]
table = [[i, -i] for i in range(5)]
x, y = ids[:-1], ids[1:]
assert all(0 <= i < len(table) for i in ids)
h = [table[i] for i in x]
assert h[2] == [2, -2] and y[2] == 3
print(x, y, h)
