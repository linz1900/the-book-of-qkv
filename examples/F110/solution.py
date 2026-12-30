def mib(q, k=None, batch=1, heads=8, hidden=4096, width=2):
    k = q if k is None else k
    if min(q, k, batch, heads, hidden, width) < 1:
        raise ValueError("positive dimensions required")
    unit = batch * q * width / 2**20
    return hidden * unit, heads * k * unit
