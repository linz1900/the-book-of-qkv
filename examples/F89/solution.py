def head_size(vocab, context, width, heads, layers):
    for n in (vocab, context, width, heads, layers):
        if type(n) is not int or n < 1:
            raise ValueError("dimensions must be positive integers")
    if width % heads:
        raise ValueError("width must be divisible by heads")
    return width // heads


cpu = dict(vocab=9, context=8, width=16, heads=2, layers=2)
trial_8gb = dict(vocab=4096, context=256, width=256, heads=8, layers=4)
