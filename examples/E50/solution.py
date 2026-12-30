"""E50 · 本机模拟参数聚合和梯度分发。
NumPy simulation for one linear layer. No GPU collective is required.
"""
import numpy as np


class LinearWrapper:
    def __init__(self, weight, world, mode="fsdp", sizes=None):
        w = np.array(weight,dtype=float,copy=True)
        if w.ndim != 2 or not w.size or not np.isfinite(w).all():
            raise ValueError("expected finite matrix")
        if type(world) is not int or world <= 0 or mode not in ("dp","fsdp"):
            raise ValueError("invalid mode or number of ranks")
        self.shape,self.world,self.mode = w.shape,world,mode
        if sizes is None:
            sizes = [len(x) for x in np.array_split(w.ravel(),world)]
        if (len(sizes) != world or sum(sizes) != w.size or
                any(type(n) is not int or n < 0 for n in sizes)):
            raise ValueError("invalid partition")
        self.sizes = tuple(sizes)
        self.parts = self.split(w)

    def split(self,w):
        if self.mode == "dp":
            return [w.copy() for _ in range(self.world)]
        cuts = np.cumsum(self.sizes)[:-1]
        return [s.copy() for s in np.split(w.ravel(),cuts)]

    def gather(self):
        if len(self.parts) != self.world:
            raise ValueError("missing rank")
        if self.mode == "dp":
            if any(p.shape != self.shape or not np.array_equal(p,self.parts[0])
                   for p in self.parts):
                raise ValueError("replicas disagree")
            return self.parts[0].copy()
        if any(p.shape != (n,) for p,n in zip(self.parts,self.sizes)):
            raise ValueError("missing or truncated parameter shard")
        return np.concatenate(self.parts).reshape(self.shape)

    def forward(self,x):
        x = np.asarray(x,dtype=float)
        if x.ndim != 2 or x.shape[1] != self.shape[1]:
            raise ValueError("wrong input width")
        return x @ self.gather().T

    def step(self,batches,lr=.01):
        if len(batches) != self.world or not 0 < lr < np.inf:
            raise ValueError("invalid update")
        weight = self.gather()
        grad = np.zeros_like(weight)
        n = 0
        for x,y in batches:
            x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
            pred = self.forward(x)
            if pred.shape != y.shape:
                raise ValueError("target mismatch")
            grad += (pred-y).T @ x
            n += x.shape[0]
        if not n or not np.isfinite(grad).all():
            raise ValueError("empty or nonfinite gradient")
        # 对样本数求均值。Equivalent to reducing then scattering gradients.
        updated = weight - lr*grad/n
        if not np.isfinite(updated).all():
            raise OverflowError("invalid weight")
        self.parts = self.split(updated)


if __name__ == "__main__":
    args = ([[1,2],[3,4]],2)
    sharded = LinearWrapper(*args,sizes=[1,3])
    replicas = LinearWrapper(*args,mode="dp")
    assert sharded.forward([[2,1]]).tolist() == [[4.,10.]]
    batches = [([[2,1]],[[2,9]]),([[1,0],[0,1]],[[0,0],[0,0]])]
    for model in (sharded,replicas):
        model.step(batches)
    np.testing.assert_allclose(sharded.gather(),replicas.gather())
    assert [p.size for p in sharded.parts] == [1,3]
    print(sharded.gather().round(5).tolist())
    sharded.parts[-1] = sharded.parts[-1][:-1]
    try:
        sharded.forward([[2,1]])
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete matrix accepted")
