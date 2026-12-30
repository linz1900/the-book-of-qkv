"""多文档拼接。Pack documents for a causal LM that shifts labels internally."""
from __future__ import annotations
import torch
from typing import Iterable


def pack(docs: Iterable[Iterable[int]], seq_len: int, pad_id: int = 0):
    """Greedy, no splitting. True means the query may attend to this key.
    不拆长文档。每段首 token 的标签忽略，防止前一段预测下一段。
    """
    if type(seq_len) is not int or seq_len <= 0:
        raise ValueError("bad sequence length")
    if type(pad_id) is not int or not 0 <= pad_id < 2**63:
        raise ValueError("bad padding id")
    rows, used = [], 0
    for doc_id, raw in enumerate(docs):
        tokens = list(raw)
        if not tokens:
            continue
        if len(tokens) > seq_len:
            raise ValueError(f"split document {doc_id} explicitly before packing")
        if any(type(t) is not int or not 0 <= t < 2**63 for t in tokens):
            raise ValueError("expected nonnegative int64 tokens")
        if not rows or used + len(tokens) > seq_len:
            rows.append([])
            used = 0
        rows[-1].append((doc_id, tokens))
        used += len(tokens)
    if not rows:
        raise ValueError("no nonempty document")
    ids = torch.full((len(rows), seq_len), pad_id, dtype=torch.long)
    segments = torch.full_like(ids, -1)
    positions = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for b, row in enumerate(rows):
        start = 0
        for doc_id, tokens in row:
            end = start + len(tokens)
            ids[b, start:end] = torch.tensor(tokens)
            segments[b, start:end] = doc_id
            positions[b, start:end] = torch.arange(len(tokens))
            labels[b, start+1:end] = ids[b, start+1:end]
            start = end
    # 有效性来自文档位置，不能靠 token 数值猜测。A real token can equal pad_id.
    valid = segments >= 0
    same = segments[:, :, None] == segments[:, None, :]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool).tril()
    allowed = same & valid[:, :, None] & valid[:, None, :] & causal
    return dict(input_ids=ids, labels=labels, valid=valid, doc_ids=segments,
                position_ids=positions, allowed=allowed[:,None])


if __name__ == "__main__":
    out = pack([[4,5], [], [8,9,2], [4], [8,9]], 5, pad_id=9)
    assert out["labels"].tolist() == [[-100,5,-100,9,2],[-100,-100,9,-100,-100]]
    assert out["position_ids"][0].tolist() == [0,1,0,1,2]
    assert out["valid"][1].tolist() == [True, True, True, False, False]
    mask = out["allowed"]
    assert mask.shape == (2,1,5,5) and mask[0].sum() == 9
    visible = [row.nonzero().flatten().tolist() for row in mask[0,0]]
    assert visible == [[0], [0,1], [2], [2,3], [2,3,4]]
    assert not mask[0,0,2,1] and not mask[1,0,4].any()
    # 单 token 段没有有效预测目标。Skip empty loss reductions.
    assert (pack([[3], [4]], 2)["labels"] == -100).all()
    try:
        pack([[1,2,3]], 2)
    except ValueError:
        print(out["labels"].tolist())
    else:
        raise AssertionError("oversize document was silently truncated")
