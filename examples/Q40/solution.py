"""Q40 · 保留多条候选，直到剩余路径不可能胜出。
Beam search over a callable that returns logits for a prefix.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Beam:
    tokens: tuple
    logp: float
    ended: bool

    def score(self, alpha):
        return self.logp / len(self.tokens)**alpha


def beam_search(model, prompt=(), *, eos=0, width=4, n_best=1,
                max_new=32, alpha=1., early_stopping=True):
    """Includes EOS in output and generated length. Prefix is excluded."""
    if any(type(x) is not int for x in (width,n_best,max_new,eos)):
        raise TypeError("integer limits required")
    if not 1 <= n_best <= width or max_new < 1 or not 0 <= alpha <= 10:
        raise ValueError("invalid beam limits or length exponent")
    prompt = tuple(prompt)
    active = [Beam((),0.,False)]
    finished = []
    vocab = None

    def order(b):
        return -b.score(alpha), b.tokens

    for _ in range(max_new):
        next_live = []
        for beam in active:
            z = tuple(model(prompt + beam.tokens))
            if vocab is None:
                vocab = len(z)
            if len(z) != vocab or not 0 <= eos < vocab:
                raise ValueError("inconsistent vocabulary or EOS")
            if any(x != -math.inf and not math.isfinite(x) for x in z):
                raise ValueError("nonfinite score")
            top = max(z)
            if top == -math.inf:
                continue  # 无可选词。Discard this dead branch.
            den = math.log(math.fsum(math.exp(x-top) for x in z))
            for token, x in enumerate(z):
                if x == -math.inf:
                    continue
                path = Beam(beam.tokens+(token,),beam.logp+(x-top)-den,
                            token == eos)
                (finished if path.ended else next_live).append(path)
        finished = sorted(finished,key=order)[:n_best]
        active = sorted(next_live,key=order)[:width]
        if not active:
            break
        if early_stopping and len(finished) == n_best:
            # 最乐观也只能再加 0。Future log probabilities are <= 0.
            upper = max(b.logp/max_new**alpha for b in active)
            if finished[-1].score(alpha) > upper:
                break
    result = sorted(finished+active,key=order)[:n_best]
    if not result:
        raise ValueError("no reachable sequence")
    return result  # May contain fewer than n_best when support is smaller.


if __name__ == "__main__":
    def model(prefix):
        if not prefix:
            return (math.log(.6),math.log(.4))
        return (0.,-math.inf) if len(prefix) == 3 else (-math.inf,0.)

    raw = beam_search(model,n_best=2,alpha=0,max_new=6)
    norm = beam_search(model,n_best=2,alpha=1,max_new=6)
    assert [b.tokens for b in raw] == [(0,),(1,1,1,0)]
    assert norm == raw[::-1]
    assert norm == beam_search(model,n_best=2,max_new=6,early_stopping=False)
    assert all(b.ended for b in norm)
    calls = []
    def certain(prefix):
        calls.append(prefix)
        return (0.,-20.)
    assert beam_search(certain,max_new=5)[0].tokens == (0,)
    assert len(calls) == 1
    unfinished = beam_search(lambda _: (-math.inf,0.),max_new=3)
    assert unfinished[0] == Beam((1,1,1),0.,False)
    try:
        beam_search(lambda _: (-math.inf,-math.inf))
    except ValueError:
        pass
    else:
        raise AssertionError("dead end accepted")
    print([(x.tokens,round(x.score(1),4)) for x in norm])
