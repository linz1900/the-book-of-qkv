"""Q54 · 图像插入 / Replace placeholders while preserving text supervision."""
import torch
from torch.nn.utils.rnn import pad_sequence


def insert(ids, labels, images, marker=-1, ignore=-100):
    """Per sample, images is a list of image token ID vectors."""
    if (ids.ndim != 1 or ids.numel() == 0 or ids.shape != labels.shape or
            ids.dtype != torch.long or labels.dtype != torch.long):
        raise ValueError("align text and label vectors")
    if int((ids == marker).sum()) != len(images):
        raise ValueError("one image per placeholder")
    if any(v.ndim != 1 or not v.numel() or v.dtype != torch.long or
           v.eq(marker).any() for v in images):
        raise ValueError("need nonempty images without placeholders")
    x, y = [], []
    index = 0
    for i, token in enumerate(ids.tolist()):
        if token == marker:
            v = images[index].to(ids.device)
            index += 1
            x.append(v)
            y.append(torch.full_like(v, ignore))
        else:
            x.append(ids[i:i+1])
            # 保留提示词原有屏蔽。Keep original prompt exclusions.
            y.append(labels[i:i+1].to(ids.device))
    return torch.cat(x), torch.cat(y)


def collate(samples, pad=0, ignore=-100):
    if not samples:
        raise ValueError("empty batch")
    xs, ys = zip(*(insert(*s, ignore=ignore) for s in samples))
    x = pad_sequence(xs, batch_first=True, padding_value=pad)
    y = pad_sequence(ys, batch_first=True, padding_value=ignore)
    widths = torch.tensor([len(v) for v in xs], device=x.device)
    visible = torch.arange(x.size(1), device=x.device)[None, :] < widths[:, None]
    return x, y, visible


if __name__ == "__main__":
    t = torch.tensor
    example = (t([4, -1, 8]), t([-100, -1, 8]), [t([91, 92])])
    x, y, keep = collate([example, (t([0]), t([0]), [])])
    assert x[0].tolist() == [4, 91, 92, 8]
    assert y[0].tolist() == [-100, -100, -100, 8]
    assert keep[1].tolist() == [True, False, False, False]
    assert insert(t([-1, -1]), t([0, 0]), [t([1]), t([2])])[0].tolist() == [1, 2]
    for bad in ([], [t([1]), t([2])]):
        try:
            insert(*example[:2], bad)
        except ValueError:
            continue
        raise AssertionError("placeholder count mismatch accepted")
    print(y.tolist())
