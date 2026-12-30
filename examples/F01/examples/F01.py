def mean(xs):
    if not xs:
        return None
    return sum(xs) / len(xs)

assert mean([]) is None
assert mean([2, 4, 9]) == 5
print(mean([2, 4, 9]))
assert mean([-2, 2]) == 0
