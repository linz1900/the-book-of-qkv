"""Preserve time bins even if every entry in a bin is masked."""
from statistics import mean
from itertools import zip_longest

def pool(values, valid):
    missing = object()
    out, pair, i = [], [], -1
    for i,(v,keep) in enumerate(zip_longest(values,valid,fillvalue=missing)):
        if v is missing or keep is missing or keep not in (0,1):
            raise ValueError("one validity bit per value")
        if keep:
            pair.append(v)
        if i%2:
            out.append(float(mean(pair)) if pair else None)
            pair = []
    if i % 2 == 0:
        out.append(float(mean(pair)) if pair else None)
    return out
