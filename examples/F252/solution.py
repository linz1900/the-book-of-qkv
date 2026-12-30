import torch


def residency(reshard, sizes=(8, 12)):
    if not sizes or any(n <= 0 or n % 2 for n in sizes):
        raise ValueError("two equal shards per layer required")
    shards = [torch.arange(n).chunk(2) for n in sizes]
    base = sum(pair[0].numel() for pair in shards)
    full, points = {}, [("start", base)]
    gathers = 0

    def mark(event):
        points.append((event, base + sum(t.numel() for t in full.values())))

    for phase, order in [
        ("F", range(len(sizes))),
        ("B", reversed(range(len(sizes)))),
    ]:
        for i in order:
            if i not in full:
                full[i] = torch.cat(shards[i])
                gathers += 1
            assert torch.equal(full[i], torch.arange(sizes[i]))
            mark(phase + str(i))
            if phase == "B" or reshard:
                del full[i]
                mark("free" + str(i))
    return points, gathers
