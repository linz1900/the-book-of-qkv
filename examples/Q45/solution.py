"""Q45 · 各分片只更新自己的 Adam 状态。
Local NumPy simulation of partitioned Adam with gathered parameter replicas.
"""
import numpy as np


class ShardedAdam:
    def __init__(self, weights, world, lr=.01, beta1=.9, beta2=.999, eps=1e-8):
        w = np.asarray(weights,dtype=np.float64)
        if w.ndim != 1 or not w.size or not np.isfinite(w).all():
            raise ValueError("expected a finite weight vector")
        if type(world) is not int or world < 1:
            raise ValueError("invalid rank count")
        if not (0 < lr < np.inf and 0 < eps < np.inf
                and 0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("invalid Adam settings")
        self.world, self.size, self.step = world,w.size,0
        self.lr,self.b1,self.b2,self.eps = lr,beta1,beta2,eps
        self.shards = []
        for rank in range(world):
            ids = np.arange(rank,w.size,world)
            local = w[ids].copy()
            self.shards.append((ids,local,np.zeros_like(local),np.zeros_like(local)))

    def gather(self):
        w = np.empty(self.size)
        for ids,p,_,_ in self.shards:
            w[ids] = p
        return w

    def update(self, local_grads):
        grads = np.asarray(local_grads,dtype=np.float64)
        if grads.shape != (self.world,self.size) or not np.isfinite(grads).all():
            raise ValueError("need one finite gradient row per rank")
        t = self.step+1
        next_shards = []
        # 用切片模拟 reduce-scatter。Stage updates before publishing.
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            for ids,p,m,v in self.shards:
                g = grads[:,ids].mean(axis=0)
                m = self.b1*m + (1-self.b1)*g
                v = self.b2*v + (1-self.b2)*g*g
                mhat = m/(1-self.b1**t)
                vhat = v/(1-self.b2**t)
                p = p - self.lr*mhat/(np.sqrt(vhat)+self.eps)
                next_shards.append((ids,p,m,v))
        self.shards,self.step = next_shards,t
        full = self.gather()
        return [full.copy() for _ in range(self.world)]


if __name__ == "__main__":
    opt = ShardedAdam([1.,1.,1.],2)
    ids = np.concatenate([s[0] for s in opt.shards])
    assert sorted(ids.tolist()) == [0,1,2]
    w,m,v = np.ones(3),np.zeros(3),np.zeros(3)
    for t,g in enumerate([[[2,1,4],[4,3,6]],np.zeros((2,3))],1):
        replicas = opt.update(g)
        grad = np.mean(g,axis=0)
        m = .9*m + .1*grad
        v = .999*v + .001*grad**2
        w -= .01*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        for row in replicas:
            np.testing.assert_allclose(row,w,rtol=1e-12)
    before = opt.gather()
    try:
        opt.update([[1,2,3]])
    except ValueError:
        pass
    else:
        raise AssertionError("missing rank accepted")
    assert opt.step == 2 and np.array_equal(before,opt.gather())
    print(w.round(6).tolist())
