import torch
import torch.nn.functional as F


def trial(mode, device="cpu", steps=12):
    if mode not in ("full", "lora", "q4"):
        raise ValueError("unknown method")
    gen = torch.Generator().manual_seed(42)
    w = torch.randn(16, 32, generator=gen) * 0.1
    delta = torch.randn(16, 2, generator=gen) @ torch.randn(
        2, 32, generator=gen
    )
    x = torch.randn(80, 32, generator=gen)
    y = x @ (w + 0.01 * delta).T
    a = torch.randn(2, 32, generator=gen) * 0.05
    b = torch.zeros(16, 2)
    if mode == "q4":
        rows = w.reshape(-1, 32)
        table = torch.tensor(
            [
                -1.0,
                -0.6961928,
                -0.5250731,
                -0.3949175,
                -0.2844414,
                -0.1847734,
                -0.0910500,
                0.0,
                0.0795803,
                0.1609302,
                0.2461123,
                0.3379152,
                0.4407098,
                0.5626170,
                0.7229568,
                1.0,
            ]
        )
        scale = rows.abs().amax(1, keepdim=True).clamp_min(1e-9)
        distance = ((rows / scale).unsqueeze(-1) - table).abs()
        ids = distance.argmin(-1).byte().flatten()
        table = table.to(device)
        packed = (ids[::2] | (ids[1::2] << 4)).to(device)
        scale = scale.to(device)

        def base():
            both = torch.stack((packed & 15, packed >> 4), dim=-1)
            return table[both.long().reshape(16, 32)] * scale

        tensors = [packed, scale, table]
        expected = table[ids.long().to(device)].reshape(16, 32) * scale
        torch.testing.assert_close(base(), expected)
        del expected
    else:
        dense = w.to(device).requires_grad_(mode == "full")

        def base():
            return dense

        tensors = [dense]
    if mode == "full":
        trainable = [dense]

        def predict(inputs):
            return inputs @ dense.T

    else:
        a, b = [z.to(device).requires_grad_() for z in (a, b)]
        trainable = [a, b]
        tensors.extend(trainable)

        def predict(inputs):
            return inputs @ base().T + (inputs @ a.T) @ b.T

    stored = sum(t.numel() * t.element_size() for t in tensors)
    x, y = x.to(device), y.to(device)
    initial = [t.detach().cpu().clone() for t in trainable]
    opt = torch.optim.Adam(trainable, lr=0.01)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(predict(x[:64]), y[:64]).backward()
        opt.step()
    peak = None
    if device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    with torch.no_grad():
        mse = F.mse_loss(predict(x[64:]), y[64:]).item()
    changed = any(
        not torch.equal(start, end.detach().cpu())
        for start, end in zip(initial, trainable)
    )
    return stored, peak, mse, changed
