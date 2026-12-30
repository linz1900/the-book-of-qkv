"""断点恢复只认完成更新的批次。Resume from committed batches, ignoring prefetch."""
from __future__ import annotations
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
import os
from itertools import zip_longest


def mismatch(expected, observed):
    """First difference in two batch logs, including a missing tail."""
    gap=object()
    for i,(a,b) in enumerate(zip_longest(expected,observed,fillvalue=gap)):
        if a is gap or b is gap or a!=b:
            return i, None if a is gap else a, None if b is gap else b
    return None


class Loader:
    """Finite precomputed permutations of IDs 0..N-1, using one training worker.
    每轮排列也存进快照。只允许按顺序提交，不用已预取的末尾位置覆盖游标。
    """
    def __init__(self, orders, size: int, drop_last: bool = False):
        if type(size) is not int or size <= 0 or type(drop_last) is not bool:
            raise ValueError("check batch size and tail policy")
        if not orders or not orders[0]:
            raise ValueError("empty dataset")
        self.orders = [list(row) for row in orders]
        n = len(orders[0])
        if any(any(type(i) is not int for i in row) or sorted(row) != list(range(n))
               for row in self.orders):
            raise ValueError("expected a permutation per epoch")
        self.size, self.drop_last = size, drop_last
        self.stop = n - n % size if drop_last else n
        if not self.stop:
            raise ValueError("drop_last removes all batches")
        self.epoch = self.cursor = 0

    def prefetch(self, depth: int):
        """Peek without committing. Stop at epoch boundaries."""
        if self.epoch == len(self.orders):
            return []
        if type(depth) is not int or depth < 1:
            raise ValueError("positive depth required")
        order = self.orders[self.epoch]
        end = min(self.stop, self.cursor + self.size*depth)
        return [(self.epoch,i,order[i:i+self.size]) for i in range(self.cursor,end,self.size)]

    def commit(self, batch):
        if self.prefetch(1) != [batch]:
            raise ValueError("out-of-order or repeated update")
        self.cursor += len(batch[2])
        if self.cursor == self.stop:
            self.epoch += 1
            self.cursor = 0

    def save(self, path: Path, model: dict):
        # 模型和游标同一文件原子替换。One snapshot, one filesystem rename.
        data = dict(orders=self.orders, size=self.size, drop_last=self.drop_last,
                    epoch=self.epoch, cursor=self.cursor, model=model)
        payload = json.dumps(data, allow_nan=False)
        tmp=None
        try:
            with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            if tmp is not None:
                Path(tmp.name).unlink(missing_ok=True)

    @classmethod
    def resume(cls, path: Path):
        data = json.loads(path.read_text())
        loader = cls(data["orders"], data["size"], data["drop_last"])
        e, c = data["epoch"], data["cursor"]
        if (type(e) is not int or not 0 <= e <= len(loader.orders)
                or type(c) is not int or not 0 <= c < loader.stop or c % loader.size
                or (e == len(loader.orders) and c != 0)):
            raise ValueError("invalid checkpoint position")
        loader.epoch, loader.cursor = e, c
        return loader, data["model"]


def update(loader, batch, model):
    # A toy model whose state depends on exact sample order.
    new = model["weight"]
    for i in batch[2]:
        new = 7*new + i
    loader.commit(batch)
    model["weight"] = new


if __name__ == "__main__":
    orders = [[4,1,3,0,2], [2,0,3,1,4]]
    loader, model = Loader(orders, 2), {"weight":0}
    first, future = loader.prefetch(2)
    update(loader, first, model)
    assert loader.cursor == 2
    with TemporaryDirectory() as folder:
        path = Path(folder) / "train.json"
        loader.save(path, model)
        resumed, state = Loader.resume(path)
        expected = loader.prefetch(5)
        # Saving cursor=4 skips a batch, cursor=0 repeats one.
        assert mismatch(expected,expected[1:])[0] == 0
        assert mismatch(expected,[first]+expected)[0] == 0
        observed = resumed.prefetch(5)
        assert mismatch(expected,observed) is None and observed[0] == future
        assert first[2] + observed[0][2] + observed[1][2] == orders[0]
        for batch in observed:
            update(loader,batch,model)
            update(resumed,batch,state)
        assert state == model
        resumed.save(path,state)
        nxt, _ = Loader.resume(path)
        assert nxt.prefetch(1) == [(1,0,[2,0])]
        assert len(Loader(orders, 2, drop_last=True).prefetch(10)) == 2
        print(observed, nxt.prefetch(1))
