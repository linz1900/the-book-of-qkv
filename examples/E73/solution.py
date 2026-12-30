"""Flat attention. Count projected token positions, not individual matrix operations."""
from math import fsum, isfinite
from statistics import mean

def _average(values):
    if not values:
        return None
    try:
        return fsum(values) / len(values)
    except OverflowError:
        # A finite mean may have a sum outside the float range. Accumulate
        # exact integer ratios before rounding the quotient instead.
        return mean(values)

class Decoder:
    def __init__(self):
        self.cache = []
        self.projected = 0

    def feed(self, values, valid=None):
        xs = list(values)
        flags = [True]*len(xs) if valid is None else list(valid)
        if len(xs) != len(flags) or any(x not in (0,1) for x in flags):
            raise ValueError("one validity bit per input")
        pairs = [(0, v) for v, keep in zip(xs, flags) if keep]
        if any(not isfinite(v) for _,v in pairs):
            raise ValueError("nonfinite value")
        result = _average([v for _, v in self.cache] + [v for _, v in pairs])
        self.cache.extend(pairs)
        self.projected += len(pairs)
        return result

    def feed_position(self, value, valid=True):
        """A masked query has no output, even if previous positions were valid."""
        if valid not in (0, 1):
            raise ValueError("expected a validity bit")
        return self.feed([value]) if valid else None

    def replace_suffix(self, start, values):
        if type(start) is not int or not 0 <= start <= len(self.cache):
            raise ValueError("prefix length out of range")
        old, count = self.cache, self.projected
        self.cache = old[:start]
        try:
            return self.feed(values)
        except Exception:
            self.cache = old
            self.projected = count
            raise

def compare(prefix, suffix):
    prefix, suffix = list(prefix), list(suffix)
    dec = Decoder()
    cached = [dec.feed(prefix), dec.feed(suffix)]
    direct = [_average(x) for x in (prefix, prefix+suffix)]
    return cached, direct, dec.cache, dec.projected, 2*len(prefix)+len(suffix)
