from io import BytesIO
import torch


def storage(x):
    coo = x.to_sparse_coo().coalesce()
    csr = x.to_sparse_csr()
    choices = {
        "dense": (x, [x]),
        "COO": (coo, [coo.values(), coo.indices()]),
        "CSR": (csr, [csr.values(), csr.col_indices(), csr.crow_indices()]),
    }
    result = {}
    for label, (obj, arrays) in choices.items():
        raw = sum(a.numel() * a.element_size() for a in arrays)
        buffer = BytesIO()
        torch.save(obj, buffer)
        result[label] = (raw, buffer.tell())
    return result
