import torch
from solution import TemporalVideoEncoder


def test_signal_crossing_intermediate_padding_boundary():
    model = TemporalVideoEncoder(8)
    x = torch.zeros(2, 9, 3, 1, 1)
    x[:, 4, 0] = 7
    with torch.no_grad():
        for p in model.conv3d.parameters():
            p.zero_()
        for layer, index in zip(model.conv3d[::2], [0, 2, 1]):
            mid = layer.kernel_size[1] // 2
            layer.weight[0, 0, index, mid, mid] = 1
    trace = []
    model.conv3d[-1].register_forward_hook(lambda m, a, out: trace.append(out.detach()))
    _, valid = model(x, [5, 6], return_mask=True)
    assert valid.tolist() == [[True, True, False]] * 2
    assert trace[0][:, 0, :, 0, 0].tolist() == [[0, 0, 0], [0, 7, 0]]
