"""Q56 · 最小多模态解码器 / Tiny LLaVA-style fusion from pixels to logits."""
import torch
from torch import nn
from torch.nn import functional as F


class FusedDecoder(nn.Module):
    """One sample with zero or one image. Marker -1 is outside the vocabulary."""
    def __init__(self, vocab=20, width=8, vision=6, heads=2, patch=2, limit=16):
        super().__init__()
        dims = (vocab, width, vision, heads, patch, limit)
        if any(type(n) is not int or n < 1 for n in dims) or width % heads:
            raise ValueError("invalid model dimensions")
        self.patch = patch
        self.vision = nn.Conv2d(3, vision, patch, stride=patch)
        self.projector = nn.Sequential(nn.Linear(vision, width), nn.GELU(),
                                       nn.Linear(width, width))
        self.text = nn.Embedding(vocab, width)
        self.position = nn.Embedding(limit, width)
        self.decoder = nn.TransformerEncoderLayer(
            width, heads, 4*width, dropout=0., batch_first=True)
        self.readout = nn.Linear(width, vocab)

    def forward(self, ids, image=None, labels=None):
        if ids.ndim != 1 or not len(ids) or ids.dtype != torch.long:
            raise ValueError("expected a nonempty int64 prompt")
        if ids.min() < -1 or ids.max() >= self.text.num_embeddings:
            raise ValueError("token outside vocabulary")
        markers = ids.eq(-1).nonzero().flatten()
        if len(markers) != int(image is not None):
            raise ValueError("match each image with one marker")
        labels = ids.clone() if labels is None else labels
        if labels.shape != ids.shape or labels.dtype != ids.dtype:
            raise ValueError("labels must align with prompt")
        if labels.device != ids.device or ids.device != self.text.weight.device:
            raise ValueError("move model, labels and IDs to one device")
        # Check even the unscored first label. Markers will be replaced.
        targets = labels[(ids != -1) & (labels != -100)]
        if ((targets < 0) | (targets >= self.text.num_embeddings)).any():
            raise ValueError("label outside vocabulary")
        if image is None:
            # 纯文本不调用视觉层。Skip vision entirely on text input.
            x = self.text(ids)
        else:
            if image.device != ids.device or image.dtype != self.vision.weight.dtype:
                raise ValueError("image must match model device and dtype")
            if image.ndim != 3 or image.size(0) != 3:
                raise ValueError("image must have three channels")
            if any(n < 1 or n % self.patch for n in image.shape[1:]):
                raise ValueError("invalid image grid")
            n = (image.size(1)//self.patch)*(image.size(2)//self.patch)
            if len(ids)-1+n > self.position.num_embeddings:
                raise ValueError("image exceeds context")
            patches = self.vision(image[None]).flatten(2).transpose(1, 2)
            visual = self.projector(patches[0])
            i = markers[0].item()
            x = torch.cat([self.text(ids[:i]), visual, self.text(ids[i+1:])])
            masked = ids.new_full((n,), -100)
            labels = torch.cat([labels[:i], masked, labels[i+1:]])
        if len(x) > self.position.num_embeddings:
            raise ValueError("text exceeds context")
        positions = torch.arange(len(x), device=ids.device)
        blocked = positions[None, :] > positions[:, None]
        y = self.decoder((x + self.position(positions))[None], src_mask=blocked)
        logits = self.readout(y[0])
        # 预测下一词，忽略图块。Shift once and ignore visual targets.
        loss = (F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
                if labels[1:].ne(-100).any() else logits.reshape(-1)[:0].sum())
        return logits, labels, positions, loss


if __name__ == "__main__":
    torch.manual_seed(42)
    model = FusedDecoder()
    ids = torch.tensor([1, -1, 2])
    image = torch.randn(3, 2, 4)
    logits, labels, pos, loss = model(ids, image)
    assert logits.shape == (4, 20) and labels.tolist() == [1, -100, -100, 2]
    assert pos.tolist() == [0, 1, 2, 3]
    loss.backward()
    assert model.vision.weight.grad.norm() > 0
    changed = model(ids, -image)[0]
    torch.testing.assert_close(changed[0], logits[0])
    assert not torch.allclose(changed[2], logits[2])
    try:
        model(ids, torch.ones(3, 8, 8))
    except ValueError:
        pass
    else:
        raise AssertionError("context overflow")
    def forbid(*args):
        raise AssertionError("vision called for text")
    hook = model.vision.register_forward_hook(forbid)
    text_out = model(torch.tensor([1, 2]))
    hook.remove()
    assert text_out[2].tolist() == [0, 1]
    print(labels.tolist(), pos.tolist())
