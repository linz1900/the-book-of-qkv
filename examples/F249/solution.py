from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


class Completed(dist.Work):
    def __init__(self, tensors):
        super().__init__()
        self.future = torch.futures.Future()
        self.future.set_result(tensors)

    def wait(self, timeout=None):
        return True

    def get_future(self):
        return self.future


class LocalSum(dist.ProcessGroup):
    def __init__(self, rank, slots, barrier):
        super().__init__(rank, 2)
        self.slots, self.barrier = slots, barrier

    def getBackendName(self):
        return "shared"

    def allreduce(self, tensors, opts):
        (x,) = tensors
        if (
            x.numel() != self.slots.shape[1]
            or opts.reduceOp != dist.ReduceOp.SUM
        ):
            raise ValueError("expected one fixed-size sum")
        self.slots[self.rank()].copy_(x.reshape(-1))
        self.barrier.wait(timeout=30)  # both contributions are ready
        x.copy_(self.slots.sum(0).reshape_as(x))
        self.barrier.wait(timeout=30)  # both reads finished
        return Completed(tensors)


def one_step(rank=None, group=None):
    layer = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    x = torch.arange(1.0, 5.0).reshape(-1, 1)
    if rank is not None:
        x = x.chunk(2)[rank]
        model = (
            DDP(layer)
            if group is None
            else DDP(layer, process_group=group, init_sync=False)
        )
    else:
        model = layer
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.zero_grad()
    (model(x) - 2 * x).square().mean().backward()
    gradient = layer.weight.grad.item()
    opt.step()
    return torch.tensor([gradient, layer.weight.item()])


def train_rank(rank, uri, slots, barrier, records, use_gloo):
    if use_gloo:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=2,
            init_method=uri,
            timeout=timedelta(seconds=30),
        )
        group = None
    else:
        group = LocalSum(rank, slots, barrier)
    try:
        records[rank].copy_(one_step(rank, group))
    finally:
        if use_gloo:
            dist.destroy_process_group()


def train_pair(use_gloo=False):
    records = torch.full((2, 2), torch.nan).share_memory_()
    slots = torch.zeros(2, 1).share_memory_()
    method = "spawn" if "__file__" in globals() else "fork"
    barrier = mp.get_context(method).Barrier(2)
    with TemporaryDirectory() as directory:
        uri = (Path(directory) / "meeting").as_uri()
        args = (uri, slots, barrier, records, use_gloo)
        mp.start_processes(
            train_rank, args=args, nprocs=2, start_method=method
        )
    return records
