from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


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


def reduce_worker(rank, uri, slots, barrier, results, use_gloo):
    if use_gloo:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=2,
            init_method=uri,
            timeout=timedelta(seconds=30),
        )
        group = dist.group.WORLD
    else:
        group = LocalSum(rank, slots, barrier)
    try:
        x = torch.tensor([[1.0, 4.0], [-3.0, 2.0]][rank])
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
        results[rank].copy_(x)
    finally:
        if use_gloo:
            dist.destroy_process_group()


def two_ranks(use_gloo=False):
    results = torch.full((2, 2), torch.nan).share_memory_()
    slots = torch.zeros(2, 2).share_memory_()
    method = "spawn" if "__file__" in globals() else "fork"
    barrier = mp.get_context(method).Barrier(2)
    with TemporaryDirectory() as directory:
        uri = (Path(directory) / "meeting").as_uri()
        args = (uri, slots, barrier, results, use_gloo)
        mp.start_processes(
            reduce_worker, args=args, nprocs=2, start_method=method
        )
    return results
