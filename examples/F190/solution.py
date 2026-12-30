def stream(xs, state=0.0, a=0.5, b=1.0, c=3.0):
    for x in xs:
        state = a * state + b * x
        yield state, c * state
