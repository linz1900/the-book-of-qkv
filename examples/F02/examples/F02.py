def price(x, w, b):
    assert len(x) == len(w)
    total = b
    for a, cost in zip(x, w):
        total += a * cost
    return total

y = price([2, 3], [4, 1], 2)
assert y == 13
print(y)

# Both parameter vectors fit the two observed orders.
orders = [(2, 3), (1, 0), (0, 1)]
quotes = [[price(x, w, b) for x in orders]
          for w, b in [([4, 1], 2), ([1, 2], 5)]]
assert quotes == [[13, 6, 3], [13, 6, 7]]
print(quotes)
