import torch
for d in (4, 16, 64, 256):
    torch.manual_seed(100 + d)
    q, k = torch.randn(16000, d), torch.randn(16000, d)
    z = (q * k).sum(-1)
    print(d, *[f"{(z/b).std():.4f}" for b in (1,d**0.5,d)])
