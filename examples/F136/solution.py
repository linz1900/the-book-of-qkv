def sizes(n, group):
    if n < 0 or group < 1:
        raise ValueError("invalid count or group")
    groups = (n + group - 1) // group
    return (n + 1) // 2, 4 * groups


def pack(codes):
    if not all(type(c) is int and 0 <= c < 16 for c in codes):
        raise ValueError("four-bit codes only")
    padded = list(codes) + [0] * (len(codes) % 2)
    return bytes(lo | (hi << 4) for lo, hi in zip(padded[::2], padded[1::2]))


def unpack(blob, n):
    if n < 0 or len(blob) != (n + 1) // 2:
        raise ValueError("length mismatch")
    return [v for byte in blob for v in (byte & 15, byte >> 4)][:n]
