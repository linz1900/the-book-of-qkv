def trace(length, width, depth):
    if min(length, width) < 1 or depth < 0:
        raise ValueError("invalid geometry")
    layer = [{i} for i in range(length)]
    history = [layer]
    for _ in range(depth):
        layer = [
            set().union(*layer[max(0, i - width + 1) : i + 1])
            for i in range(length)
        ]
        history.append(layer)
    return history
