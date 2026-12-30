from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

torch.manual_seed(9)
attn = CausalAttention(4, 2)
x = torch.tensor(
    [[[1.0, 0.0, 2.0, 1.0], [0.0, -1.0, 2.0, 0.0], [3.0, 1.0, 0.0, 2.0]]]
)
parts = attn.qkv(x).chunk(3, dim=-1)
heads = attn.attend(x)
refs = []
for h in range(2):
    q, k, v = [z[..., 2 * h : 2 * h + 2] for z in parts]
    ref = F.scaled_dot_product_attention(
        q, k, v, is_causal=True, dropout_p=0.0
    )
    torch.testing.assert_close(heads[:, h], ref)
    torch.testing.assert_close(ref[:, 0], v[:, 0])
    refs.append(ref)
y = attn(x)
torch.testing.assert_close(y, attn.out(torch.cat(refs, -1)))
late = x.clone()
late[:, 2] += 10
torch.testing.assert_close(attn(late)[:, :2], y[:, :2])
early = x.clone()
early[:, 0] += 10
assert not torch.allclose(attn(early)[:, 2], y[:, 2])
y.square().sum().backward()
assert all(p.grad.abs().sum() > 0 for p in attn.parameters())
print(heads.detach())
