from torch.utils.data import DistributedSampler


def assignments(n, drop, shuffle=False, epoch=0):
    shards = []
    for rank in range(2):
        sampler = DistributedSampler(
            range(n),
            num_replicas=2,
            rank=rank,
            shuffle=shuffle,
            seed=42,
            drop_last=drop,
        )
        sampler.set_epoch(epoch)
        shards.append(list(sampler))
    return shards
