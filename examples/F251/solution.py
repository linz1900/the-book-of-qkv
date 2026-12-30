def ownership(stage, count=8, ranks=4):
    if stage not in range(4) or ranks < 1 or count < 1 or count % ranks:
        raise ValueError("expected stage 0..3 and equal nonempty shards")
    all_ids = tuple(range(count))
    width = count // ranks
    shard_at = {"parameters": 3, "gradients": 2, "optimizer": 1}
    records = []
    for rank in range(ranks):
        shard = all_ids[rank * width : (rank + 1) * width]
        records.append(
            {
                key: shard if stage >= threshold else all_ids
                for key, threshold in shard_at.items()
            }
        )
    return records


def resident_bytes(state):
    sizes = {"parameters": 2, "gradients": 2, "optimizer": 3 * 4}
    return sum(len(state[key]) * size for key, size in sizes.items())
