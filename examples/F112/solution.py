import gc
import weakref
import torch


def lifetime(device):
    cuda = device == "cuda"

    def read():
        if cuda:
            torch.cuda.synchronize()
            return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()

    before = read()
    x = torch.ones(2**20, dtype=torch.float32, device=device)
    alias = x
    ref = weakref.ref(x)
    del x
    assert ref() is alias
    live = read()
    del alias
    gc.collect()
    assert ref() is None
    released = read()
    if cuda:
        torch.cuda.empty_cache()
    return before, live, released, read()
