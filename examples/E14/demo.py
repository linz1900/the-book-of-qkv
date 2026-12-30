"""One invisible column. The deliberately broken result is a control."""
import math
import torch
from solution import scaled_dot_product_attention as read


def experiment(last=0., hidden=99.):
    q = torch.tensor([[[[1., 0.]]]])
    k = torch.tensor([[[[0., 1.], [0., -1.], [last, 0.]]]])
    v = torch.tensor([2., 6., hidden]).view(1, 1, 3, 1)
    mask = torch.tensor([[0., 0., -torch.inf]])
    result, weights = read(q, k, v, mask)
    reduced, _ = read(q, k[:, :, :2], v[:, :, :2])
    # Deliberate bug: discard the value only after dividing by all three scores.
    late = ((q @ k.transpose(-1, -2)) / math.sqrt(2)).softmax(-1)
    late[..., 2] = 0
    return weights.flatten().tolist(), result.item(), (late @ v).item(), reduced.item()


def finite_bias():
    q = torch.ones(1, 1, 1, 4)
    k = torch.ones(1, 1, 2, 4)
    v = torch.tensor([3., 9.]).view(1, 1, 2, 1)
    y, w = read(q, k, v, torch.tensor([[0., math.log(2.)]]))
    return w.flatten().tolist(), y.item()


if __name__ == "__main__":
    for key, value in [(0., 99.), (0., -99.), (1., 99.)]:
        w, early, late, removed = experiment(key, value)
        print(f"dot3={key:g} v3={value:g} w={w} early={early:g} late={late:.6f} deleted={removed:g}")
        assert early == removed == 4.
    weights, y = finite_bias()
    print(f"bias weights={weights} result={y:g}")
    assert abs(y - 7.) < 1e-5
