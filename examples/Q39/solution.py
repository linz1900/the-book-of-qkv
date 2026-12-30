"""Q39 · 先按行统计，再对候选词打分。Count histories before sampling.
Requires torch. History rows contain genuine IDs only, with padding removed.
"""
from enum import Enum
from itertools import chain
from typing import List
import math
import torch


class PenaltyType(Enum):
    REPETITION = "repetition"
    FREQUENCY = "frequency"
    PRESENCE = "presence"


class RepetitionPenalizer:
    def __init__(self, penalty_type=PenaltyType.REPETITION, penalty=1.2,
                 penalty_alpha=0.0, penalty_beta=0.0):
        self.kind = PenaltyType(penalty_type)
        if not (1 < penalty <= 10 and 0 <= penalty_alpha <= 2
                and 0 <= penalty_beta <= 100):
            raise ValueError("penalty out of range")
        self.theta, self.alpha, self.beta = penalty, penalty_alpha, penalty_beta

    def apply(self, logits: torch.Tensor,
              token_ids_history: List[List[int]]) -> torch.Tensor:
        if logits.ndim != 2 or not logits.is_floating_point():
            raise TypeError("expected floating scores [batch, vocab]")
        b, v = logits.shape
        if not 1 <= v <= 250000 or b == 0 or len(token_ids_history) != b:
            raise ValueError("invalid vocabulary or batch")
        if not torch.isfinite(logits).all():
            raise ValueError("apply penalties before masking logits")
        if any(not isinstance(row,(list,tuple)) for row in token_ids_history):
            raise ValueError("expected a sequence per history")
        lengths = list(map(len, token_ids_history))
        if max(lengths) > 10000:
            raise ValueError("history too long")
        if sum(lengths) == 0:
            return logits.clone()

        # 只把不等长列表打平。All scoring and counting is vectorized.
        raw = list(chain.from_iterable(token_ids_history))
        # Mixed booleans and integers would be promoted before inspection.
        if any(type(j) is not int or not 0 <= j < v for j in raw):
            raise ValueError("invalid token ID")
        ids = torch.tensor(raw, dtype=torch.long, device=logits.device)
        repeat = torch.tensor(lengths, device=logits.device)
        rows = torch.arange(b, device=logits.device).repeat_interleave(repeat)
        counts = torch.zeros(b*v, dtype=torch.long, device=logits.device)
        counts.scatter_add_(0, rows*v + ids, torch.ones_like(ids))
        counts = counts.view(b, v)
        seen = counts > 0
        z = logits.double() if logits.dtype == torch.float64 else logits.float()
        if self.kind is PenaltyType.REPETITION:
            adjusted = torch.where(z > 0, z/self.theta, z*self.theta)
            result = torch.where(seen, adjusted, z)
        elif self.kind is PenaltyType.FREQUENCY:
            result = z - counts.to(z.dtype)*self.alpha
        else:
            result = z - seen.to(z.dtype)*self.beta
        out = result.to(logits.dtype)
        if not torch.isfinite(out).all():
            raise OverflowError("penalized scores exceed output dtype")
        return out


if __name__ == "__main__":
    z = torch.tensor([[-2.,4.,3.],[4.,4.,3.],[4.,4.,3.]])
    histories = [[0,0,1,0],[0,0],[]]
    rep = RepetitionPenalizer(penalty=2)
    freq = RepetitionPenalizer(PenaltyType.FREQUENCY, penalty_alpha=.5)
    pres = RepetitionPenalizer(PenaltyType.PRESENCE, penalty_beta=1.)
    assert rep.apply(z,histories)[0].tolist() == [-4.,2.,3.]
    assert freq.apply(z,histories)[0].tolist() == [-3.5,3.5,3.]
    assert pres.apply(z,histories)[0].tolist() == [-3.,3.,3.]
    first = freq.apply(rep.apply(z,histories),histories)
    second = rep.apply(freq.apply(z,histories),histories)
    assert first[1,0] == 1. and second[1,0] == 1.5
    assert torch.equal(first[2],z[2])
    assert rep.apply(z[:1],[[0,1,2]])[0].tolist() == [-4.,2.,1.5]
    assert torch.equal(rep.apply(z,[[],[],[]]),z)
    try:
        rep.apply(z[:1],[[-1]])
    except ValueError:
        pass
    else:
        raise AssertionError("negative ID accepted")
    print(first.tolist())
